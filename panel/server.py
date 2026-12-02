"""本地静态服务器：禁用缓存，并把存档分文件写入仓库目录。

存档结构（panel/data）：
  meta.json              当前画板、文件夹、备忘录、素材索引、画板顺序
  boards/<id>.json       每个画板一个文件
  trash/<id>.json        回收站里的画板，每个一个文件
  assets/<id>.<ext>       截图库图片
  workspace.legacy.json  旧版单文件存档（首次拆分后保留作备份，可删除）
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
BOARD_DIR = os.path.join(DATA_DIR, 'boards')
TRASH_DIR = os.path.join(DATA_DIR, 'trash')
ASSET_DIR = os.path.join(DATA_DIR, 'assets')
META_FILE = os.path.join(DATA_DIR, 'meta.json')
LEGACY_FILE = os.path.join(DATA_DIR, 'workspace.json')
LEGACY_BAK = os.path.join(DATA_DIR, 'workspace.legacy.json')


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


def safe_id(value):
    return re.sub(r'[^A-Za-z0-9_-]', '', str(value or ''))


def read_json(path):
    try:
        with open(path, 'rb') as f:
            return json.loads(f.read().decode('utf-8'))
    except Exception:
        return None


def prune_dir(dir_path, keep_names):
    if not os.path.isdir(dir_path):
        return
    for name in os.listdir(dir_path):
        if name not in keep_names:
            try:
                os.remove(os.path.join(dir_path, name))
            except OSError:
                pass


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

    def _load_all(self):
        """返回 {payload, assets, assetFolders}；优先分文件结构，其次旧版单文件。"""
        meta = read_json(META_FILE)
        if isinstance(meta, dict):
            boards = []
            for bid in meta.get('boardIds') or []:
                b = read_json(os.path.join(BOARD_DIR, safe_id(bid) + '.json'))
                if isinstance(b, dict):
                    boards.append(b)
            trashed = []
            for bid in meta.get('trashedIds') or []:
                b = read_json(os.path.join(TRASH_DIR, safe_id(bid) + '.json'))
                if isinstance(b, dict):
                    trashed.append(b)
            return {
                'payload': {
                    'boards': boards,
                    'trashed': trashed,
                    'folders': meta.get('folders') or [],
                    'activeBoardId': meta.get('activeBoardId'),
                    'memos': meta.get('memos'),
                },
                'assets': meta.get('assets') or [],
                'assetFolders': meta.get('assetFolders') or [],
            }
        legacy = read_json(LEGACY_FILE)
        if isinstance(legacy, dict):
            return legacy
        return None

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == '/api/data':
            obj = self._load_all()
            if not obj:
                self._json(404, {'error': 'no data'})
                return
            self._json(200, obj)
            return
        super().do_GET()

    def _save_split(self, obj):
        payload = obj.get('payload') or {}
        boards = payload.get('boards') or []
        trashed = payload.get('trashed') or []
        board_ids = []
        for b in boards:
            bid = safe_id(b.get('id'))
            if not bid:
                continue
            board_ids.append(bid)
            atomic_write(os.path.join(BOARD_DIR, bid + '.json'),
                         json.dumps(b, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
        trash_ids = []
        for b in trashed:
            bid = safe_id(b.get('id'))
            if not bid:
                continue
            trash_ids.append(bid)
            atomic_write(os.path.join(TRASH_DIR, bid + '.json'),
                         json.dumps(b, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
        prune_dir(BOARD_DIR, set(bid + '.json' for bid in board_ids))
        prune_dir(TRASH_DIR, set(bid + '.json' for bid in trash_ids))

        meta = {
            'activeBoardId': payload.get('activeBoardId'),
            'memos': payload.get('memos'),
            'folders': payload.get('folders') or [],
            'boardIds': board_ids,
            'trashedIds': trash_ids,
            'assets': obj.get('assets') or [],
            'assetFolders': obj.get('assetFolders') or [],
        }
        atomic_write(META_FILE, json.dumps(meta, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))

        # 旧版单文件只保留一份备份，之后不再作为主数据
        if os.path.exists(LEGACY_FILE):
            if not os.path.exists(LEGACY_BAK):
                os.replace(LEGACY_FILE, LEGACY_BAK)
            else:
                os.remove(LEGACY_FILE)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path == '/api/data':
            try:
                obj = json.loads(self._body().decode('utf-8'))
            except Exception:
                self._json(400, {'error': 'bad json'})
                return
            self._save_split(obj)
            # 清理已不在素材索引中的图片文件（仅当请求里带了 assets 索引）
            keep = set()
            assets_index = obj.get('assets')
            for a in assets_index if isinstance(assets_index, list) else []:
                name = os.path.basename(str(a.get('file') or ''))
                if name:
                    keep.add(name)
            if isinstance(assets_index, list):
                prune_dir(ASSET_DIR, keep)
            self._json(200, {'ok': True})
            return
        if path == '/api/asset':
            q = urllib.parse.parse_qs(parsed.query)
            aid = safe_id((q.get('id') or [''])[0])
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
