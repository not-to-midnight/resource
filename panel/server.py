"""本地静态服务器：禁用缓存，并提供把存档写入仓库目录的接口。

存档位置：
  data/workspace.json   画板 / 文件夹 / 备忘录 / 回收站
  data/assets/*         截图库图片
"""
import sys
import os
import json
import re
import tempfile
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, 'data')
ASSET_DIR = os.path.join(DATA_DIR, 'assets')
DATA_FILE = os.path.join(DATA_DIR, 'workspace.json')


def atomic_write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Expires', '0')
        super().end_headers()

    def log_message(self, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get('Content-Length') or 0)
        return self.rfile.read(length) if length else b''

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == '/api/data':
            if not os.path.exists(DATA_FILE):
                self._json(404, {'error': 'no data'})
                return
            with open(DATA_FILE, 'rb') as f:
                body = f.read()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path == '/api/data':
            body = self._body()
            try:
                obj = json.loads(body.decode('utf-8'))
            except Exception:
                self._json(400, {'error': 'bad json'})
                return
            atomic_write(DATA_FILE, json.dumps(obj, ensure_ascii=False).encode('utf-8'))
            # 清理已不在素材索引中的图片文件（仅当请求里带了 assets 索引）
            keep = set()
            assets_index = obj.get('assets')
            for a in assets_index if isinstance(assets_index, list) else []:
                name = os.path.basename(str(a.get('file') or ''))
                if name:
                    keep.add(name)
            if isinstance(assets_index, list) and os.path.isdir(ASSET_DIR):
                for name in os.listdir(ASSET_DIR):
                    if name not in keep:
                        try:
                            os.remove(os.path.join(ASSET_DIR, name))
                        except OSError:
                            pass
            self._json(200, {'ok': True})
            return
        if path == '/api/asset':
            q = urllib.parse.parse_qs(parsed.query)
            aid = re.sub(r'[^A-Za-z0-9_-]', '', (q.get('id') or [''])[0])
            ext = re.sub(r'[^a-z0-9]', '', (q.get('ext') or ['png'])[0].lower()) or 'png'
            if not aid:
                self._json(400, {'error': 'bad id'})
                return
            data = self._body()
            name = aid + '.' + ext
            atomic_write(os.path.join(ASSET_DIR, name), data)
            self._json(200, {'ok': True, 'file': name})
            return
        self._json(404, {'error': 'not found'})


if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
