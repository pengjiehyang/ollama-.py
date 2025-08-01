from flask import Flask, request, jsonify, render_template, Response
from flask_cors import CORS  # 導入 Flask-CORS，用於處理跨域請求
from waitress import serve  # 導入 Waitress 伺服器
import ollama  # 導入 Ollama Python 客戶端函式庫
import requests  # 導入 requests 函式庫，用於處理 ollama 客戶端不直接支援的 API (如 tags, pull, delete)
import json  # 導入 json 函式庫，用於處理串流解析
import webbrowser  # 導入 webbrowser 函式庫，用於自動開啟瀏覽器
import os  # 導入 os 函式庫，用於關閉應用程式
import sys  # 導入 sys 函式庫，用於更優雅地關閉應用程式

app = Flask(__name__)
CORS(app)  # 啟用 CORS，允許前端從不同來源訪問此伺服器

# Ollama 服務的實際地址
OLLAMA_SERVER_URL = "http://localhost:11434"

# 路由：用於提供前端 HTML 檔案
@app.route('/')
def serve_index():
    # 假設 index.html 檔案位於 'templates' 資料夾中
    # Flask 會自動在 'templates' 資料夾中尋找模板檔案
    return render_template('index.html')

# 新增的路由：用於生成對話標題
@app.route('/api/generate_title', methods=['POST'])
def generate_title():
    """
    這個路由專門用於根據對話的第一句話生成一個簡潔的標題。
    它不直接代理任何 Ollama 端點，而是使用 Ollama 的 /api/generate 進行內部呼叫。
    """
    try:
        json_data = request.get_json()
        prompt_content = json_data.get('prompt', '')
        model_name = json_data.get('model', 'llama3')  # 預設使用 llama3

        # 為了生成標題，我們只取前幾句作為上下文
        short_prompt = f"請用繁體中文根據以下對話生成一個簡潔的、不超過5個字的標題。只回覆標題，不要包含任何多餘的文字。\n\n對話：{prompt_content}"

        app.logger.info(f"Generating title with model: {model_name}, prompt: {short_prompt}")

        # 使用 ollama Python 客戶端進行呼叫
        response = ollama.generate(model=model_name, prompt=short_prompt)

        # 擷取生成的內容，並移除多餘的空白
        title = response['response'].strip()

        # 如果標題過長，則截斷
        if len(title) > 10:
            title = title[:10] + "..."

        app.logger.info(f"Generated title: {title}")
        return jsonify({"title": title})

    except Exception as e:
        app.logger.error(f"Error generating title: {e}")
        return jsonify({"error": f"Internal Server Error: {str(e)}"}), 500

# 修正了代理路由，使其能正確地建構 Ollama API URL
@app.route('/api/proxy/<path:endpoint>', methods=['GET', 'POST', 'DELETE'])
def ollama_proxy(endpoint):
    """
    通用代理路由，將請求轉發給 Ollama 伺服器。
    它處理 GET、POST 和 DELETE 請求，並特別處理刪除模型的回應。
    """
    # 正確地組合目標 Ollama API URL
    url = f"{OLLAMA_SERVER_URL}/api/{endpoint}"
    app.logger.info(f"Proxying request to: {request.method} {url}")

    try:
        # 轉發請求到 Ollama 伺服器
        if request.method == 'POST':
            # 確保內容類型為 JSON
            if request.is_json:
                data = request.get_json()
                ollama_response = requests.post(url, json=data, stream=True)
            else:
                data = request.data
                ollama_response = requests.post(url, data=data, stream=True)
        elif request.method == 'DELETE':
            data = request.get_json()
            ollama_response = requests.delete(url, json=data)
        else: # GET
            ollama_response = requests.get(url, params=request.args)
        
        # 檢查 Ollama 的回應狀態碼
        if ollama_response.status_code >= 400:
            # 如果是錯誤回應，直接轉發錯誤給客戶端
            app.logger.error(f"Ollama API returned an error: {ollama_response.status_code} - {ollama_response.text}")
            return Response(
                ollama_response.text,
                status=ollama_response.status_code,
                mimetype=ollama_response.headers.get('Content-Type')
            )

        # 特別處理模型刪除的成功回應 (Ollama 回傳 200 OK 且 body 為空)
        if request.method == 'DELETE' and ollama_response.status_code == 200:
            app.logger.info("Model deleted successfully (handled 200 OK from Ollama).")
            return jsonify({"status": "success", "message": "Model deleted successfully."}), 200

        # 檢查刪除模型後可能出現的 204 No Content 狀態碼 (保留以防萬一)
        if ollama_response.status_code == 204:
            app.logger.info("Model deleted successfully. No content to return.")
            return jsonify({"status": "success", "message": "Model deleted successfully."}), 200

        # 如果是串流回應 (如生成文字)
        if ollama_response.headers.get('Content-Type') == 'application/x-ndjson':
            def stream_response():
                try:
                    for line in ollama_response.iter_lines():
                        if line:
                            yield line + b'\n'
                finally:
                    ollama_response.close() # 確保回應物件被關閉
            return Response(stream_response(), content_type='application/x-ndjson')
        
        # 對於非串流的 JSON 回應，直接傳回 JSON
        if 'application/json' in ollama_response.headers.get('Content-Type', ''):
            json_content = ollama_response.json()
            return jsonify(json_content), ollama_response.status_code
        
        # 對於非 2xx 的非 JSON 回應，視為錯誤
        error_message = f"Ollama API returned an unhandled response: {ollama_response.status_code} - {ollama_response.text}"
        app.logger.error(error_message)
        return jsonify({"error": error_message}), ollama_response.status_code

    except requests.exceptions.ConnectionError:
        # 捕獲連接錯誤，例如 Ollama 服務未運行
        return jsonify({"error": f"無法連接到 Ollama 服務。請確保 Ollama 正在 {OLLAMA_SERVER_URL} 運行。"}, 500)
    except requests.exceptions.HTTPError as e:
        # 捕獲來自 Ollama 伺服器的 HTTP 錯誤
        error_message = f"Ollama API returned an error: {e.response.status_code} - {e.response.text}"
        app.logger.error(error_message)
        return jsonify({"error": error_message}), e.response.status_code
    except Exception as e:
        # 捕獲其他意外錯誤
        app.logger.error(f"An unexpected error occurred in the Ollama proxy: {e}")
        return jsonify({"error": f"發生內部伺服器錯誤: {str(e)}"}), 500

# 新增的路由：用於關閉應用程式
@app.route('/shutdown', methods=['POST'])
def shutdown():
    """
    關閉應用程式的路由，用於開發和測試。
    """
    app.logger.info("Shutting down...")
    os._exit(0) # 立即退出程式

# 啟動伺服器
if __name__ == '__main__':
    # 在啟動伺服器前自動開啟瀏覽器
    try:
        webbrowser.open('http://127.0.0.1:5000')
        print("瀏覽器已自動開啟。")
    except Exception as e:
        print(f"無法自動開啟瀏覽器：{e}")

    # 使用 Waitress 伺服器以確保穩定性
    print("啟動伺服器在 http://127.0.0.1:5000...")
    serve(app, host='0.0.0.0', port=5000)