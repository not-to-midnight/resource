(function () {
  'use strict';

  var KEY = 'private-workspace-v1';
  var TEXT_COLORS = ['#1c2130', '#4a5468', '#2b6cb0', '#b5442b', '#2f855a', '#7c4d9e'];
  var STICKY_COLORS = ['#fff3bf', '#ffdfe0', '#dff5e1', '#dfeaff', '#f2e4ff', '#ffe9d5'];

  /* 记住上一次用过的文字颜色，新建文字时直接沿用 */
  var LAST_TEXT_COLOR_KEY = 'panel-last-text-color';
  var lastTextColor = (function () {
    try { return localStorage.getItem(LAST_TEXT_COLOR_KEY) || TEXT_COLORS[0]; } catch (e) { return TEXT_COLORS[0]; }
  })();
  function rememberTextColor(c) {
    if (typeof c !== 'string' || !c) return;
    lastTextColor = c;
    try { localStorage.setItem(LAST_TEXT_COLOR_KEY, c); } catch (e) { /* ignore */ }
  }

  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  var stage = $('#stage');
  var canvas = $('#canvas');
  var boardList = $('#boardList');
  var boardTitle = $('#boardTitle');
  var boardCount = $('#boardCount');
  var hint = $('#hint');
  var zoomLabel = $('#zoomLabel');
  var selbar = $('#selbar');
  var memoDrawer = $('#memoDrawer');
  var memoList = $('#memoList');
  var memoInput = $('#memoInput');
  var memoDot = $('#memoDot');
  var memoPending = $('#memoPending');
  var memoDoneCount = $('#memoDoneCount');
  var printRoot = $('#printRoot');
  var menu = $('#menu');
  var toastEl = $('#toast');
  var helpModal = $('#helpModal');
  var imageInput = $('#imageInput');
  var restoreInput = $('#restoreInput');
  var sidebar = $('#sidebar');
  var assetDrawer = $('#assetDrawer');
  var assetList = $('#assetList');
  var assetFolder = $('#assetFolder');
  var assetInput = $('#assetInput');
  var captureFolders = [];
  var activeAssetFolder = null;
  var floatingTextBar = $('#floatingTextBar');
  var shapeStyle = { stroke: '#1c2130', fill: 'transparent', lineWidth: 2 };
  var contextMenuTimer = null;
  var assetUrls = Object.create(null);
  var assetUrlPending = Object.create(null);
  var assetDbPromise = null;

  var state;
  var selection = null;
  var editingId = null;
  var spaceHeld = false;
  var history = [];
  var future = [];
  var saveTimer = null;
  var lastTap = { id: null, t: 0 };
  var lastNudge = 0;
  var toastTimer = null;

  /* ---------------- 画笔状态 ---------------- */
  var paintCanvas, paintCtx;
  var brushState = {
    active: false,
    tool: 'brush',     // 'brush' | 'eraser'
    color: '#1c2130',
    width: 2,
    eraserWidth: 16,
    hover: null,        // 橡皮指示圈位置（世界坐标）
    stroke: null        // 当前正在画的 stroke 对象（画到一半，还没 push 进 drawings）
  };

  /* ---------------- 套索选择状态 ---------------- */
  var lassoBar, lsCount;
  var lasso = {
    active: false,
    drawing: false,     // 正在圈选
    path: [],           // 圈选路径（世界坐标）
    els: [],            // 选中的元素 id
    strokes: [],        // 选中的笔迹下标（currentBoard().drawings）
    moving: false,      // 正在拖动选中内容
    moveBtn: 0,         // 拖动用的鼠标键（0 左键 / 2 右键）
    moveStart: null,
    pathStart: null,
    elStart: null,
    strokeStart: null
  };

  /* ------------------------------ utils ------------------------------ */

  function uid() {
    return 'e' + Math.random().toString(36).slice(2, 9) + Date.now().toString(36).slice(-3);
  }

  function now() { return Date.now(); }

  function clamp(n, a, b) { return Math.min(b, Math.max(a, n)); }

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
  }

  function dateStr(d) {
    var t = d || new Date();
    var p = function (n) { return n < 10 ? '0' + n : '' + n; };
    return t.getFullYear() + '-' + p(t.getMonth() + 1) + '-' + p(t.getDate());
  }

  function toast(msg) {
    toastEl.textContent = msg;
    toastEl.hidden = false;
    requestAnimationFrame(function () { toastEl.classList.add('show'); });
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      toastEl.classList.remove('show');
      setTimeout(function () { toastEl.hidden = true; }, 220);
    }, 2600);
  }

  /* ------------------------------ state ------------------------------ */

  function createBoard(name, mode, bg) {
    var m = mode === 'finite' ? 'finite' : 'infinite';
    var b = bg === 'blank' || bg === 'dot' || bg === 'grid' || bg === 'line' ? bg : (m === 'finite' ? 'blank' : 'dot');
    var board = {
      id: uid(),
      name: name || '未命名画板',
      mode: m,
      bg: b,
      folderId: null,
      pageSize: m === 'finite' ? { w: 1600, h: 1000 } : null,
      createdAt: now(),
      updatedAt: now(),
      view: { x: 60, y: 60, scale: 1 },
      elements: [],
      drawings: []
    };
    if (m === 'finite') {
      // 有限画板按页组织：顶层 elements/drawings 始终是当前页的引用别名
      board.pages = [{ id: uid(), elements: board.elements, drawings: board.drawings }];
      board.activePage = 0;
    }
    return board;
  }

  /* 让 board.elements / board.drawings 指回当前页的数组（别名同步） */
  function syncPageAlias(b) {
    if (!b || b.mode !== 'finite' || !Array.isArray(b.pages) || !b.pages.length) return;
    var i = Math.min(Math.max(0, b.activePage | 0), b.pages.length - 1);
    b.activePage = i;
    b.elements = b.pages[i].elements;
    b.drawings = b.pages[i].drawings;
  }

  function defaultState() {
    var b = createBoard('灵感画板');
    b.elements = [
      { id: uid(), type: 'text', x: 120, y: 110, w: 520, h: 82, text: '我的私人工作台', fontSize: 38, color: '#1c2130' },
      { id: uid(), type: 'text', x: 122, y: 196, w: 470, h: 56, text: '在画布的任意位置双击，写下此刻的想法。', fontSize: 16, color: '#6b7280' },
      { id: uid(), type: 'sticky', x: 700, y: 130, w: 280, h: 224, text: '小提示\n\n· 双击空白处添加文字\n· 直接把图片拖到画布\n· 滚轮平移，Ctrl + 滚轮缩放\n· 选中后可调整字号与颜色', color: STICKY_COLORS[0], fontSize: 15 },
      { id: uid(), type: 'tag', x: 122, y: 296, w: 148, h: 42, text: '项目笔记', color: '#dfeaff', fontSize: 14 }
    ];
    return {
      boards: [b],
      trashed: [],
      folders: [],
      activeBoardId: b.id,
      memos: [
        { id: uid(), text: '整理本周的工作复盘', done: false, createdAt: now() },
        { id: uid(), text: '把会议纪要整理到画板上', done: false, createdAt: now() }
      ]
    };
  }

  function normalize(s) {
    if (!s || !Array.isArray(s.boards)) return defaultState();

    function normElements(arr) {
      return Array.isArray(arr) ? arr.filter(function (e) {
        return e && e.id && e.type;
      }).map(function (e) {
        return {
          id: e.id,
          type: e.type,
          x: Number(e.x) || 0,
          y: Number(e.y) || 0,
          w: Number(e.w) || 200,
          h: Number(e.h) || 100,
          text: typeof e.text === 'string' ? e.text : '',
          fontSize: Number(e.fontSize) || 16,
          color: e.color || '#1c2130',
          src: e.src || '',
          assetId: e.assetId || null,
          shape: e.shape || 'rect',
          stroke: e.stroke || '#1c2130',
          fill: e.fill || 'transparent',
          lineWidth: Number(e.lineWidth) || 2,
          directionX: e.directionX === -1 ? -1 : 1,
          directionY: e.directionY === -1 ? -1 : 1,
          bold: !!e.bold,
          italic: !!e.italic,
          bordered: !!e.bordered,
          targetBoardId: e.targetBoardId || null,
          targetAnchorId: e.targetAnchorId || null,
          align: e.align || 'left'
        };
      }) : [];
    }
    function normDrawings(arr) {
      var drawings = Array.isArray(arr) ? arr.filter(function (d) {
        return d && Array.isArray(d.points) && d.points.length;
      }).map(function (d) {
        return {
          tool: d.tool === 'eraser' ? 'eraser' : 'brush',
          color: typeof d.color === 'string' ? d.color : '#1c2130',
          width: Number(d.width) || 2,
          points: d.points.map(function (p) {
            return { x: Number(p.x) || 0, y: Number(p.y) || 0 };
          })
        };
      }) : [];
      /* 兼容旧数据：把历史橡皮遮罩转换为真正删除后的笔迹分段 */
      return drawings.some(function (d) { return d.tool === 'eraser'; }) ? bakeErasers(drawings) : drawings;
    }

    /* 锚点树：带 children 的是分组，叶子节点才是可跳转的锚点 */
    function normAnchors(arr) {
      if (!Array.isArray(arr)) return [];
      return arr.filter(function (n) { return n && n.id; }).map(function (n) {
        var out = { id: n.id, name: typeof n.name === 'string' && n.name ? n.name : '锚点' };
        if (Array.isArray(n.children)) {
          out.children = normAnchors(n.children);
        } else {
          out.x = Number(n.x) || 0;
          out.y = Number(n.y) || 0;
          out.scale = Number(n.scale) || 1;
          /* 有限页画板：记录所在页（pageId 优先，page 作为页面被删后的兜底序号） */
          if (typeof n.pageId === 'string' && n.pageId) out.pageId = n.pageId;
          if (typeof n.page === 'number' && n.page >= 0) out.page = n.page | 0;
        }
        return out;
      });
    }
    function normBoard(b) {
      var m = b.mode === 'finite' ? 'finite' : 'infinite';
      var bgOk = b.bg === 'blank' || b.bg === 'dot' || b.bg === 'grid' || b.bg === 'line';
      var bg = bgOk ? b.bg : (m === 'finite' ? 'blank' : 'dot');
      var out = {
        id: b.id,
        name: b.name || '未命名画板',
        mode: m,
        bg: bg,
        folderId: typeof b.folderId === 'string' && b.folderId ? b.folderId : null,
        pageSize: m === 'finite' && b.pageSize && b.pageSize.w ? b.pageSize : (m === 'finite' ? { w: 1600, h: 1000 } : null),
        createdAt: b.createdAt || now(),
        updatedAt: b.updatedAt || now(),
        view: (b.view && typeof b.view.x === 'number' && typeof b.view.scale === 'number') ? b.view : { x: 60, y: 60, scale: 1 },
        elements: normElements(b.elements),
        drawings: normDrawings(b.drawings)
      };
      out.anchors = normAnchors(b.anchors);
      if (m === 'finite') {
        // 多页：优先用 pages，老数据（单页）包成第一页
        var pages;
        if (Array.isArray(b.pages) && b.pages.length) {
          pages = b.pages.filter(function (p) { return p && p.id; }).map(function (p) {
            return { id: p.id, elements: normElements(p.elements), drawings: normDrawings(p.drawings) };
          });
        }
        if (!pages || !pages.length) {
          pages = [{ id: uid(), elements: out.elements, drawings: out.drawings }];
        }
        out.pages = pages;
        out.activePage = Math.min(Math.max(0, b.activePage | 0), pages.length - 1);
        out.elements = pages[out.activePage].elements;
        out.drawings = pages[out.activePage].drawings;
      }
      return out;
    }
    s.boards = s.boards.filter(function (b) { return b && b.id; }).map(normBoard);
    s.trashed = Array.isArray(s.trashed) ? s.trashed.filter(function (b) { return b && b.id; }).map(function (b) {
      var t = normBoard(b);
      t.trashedAt = b.trashedAt || now();
      return t;
    }) : [];
    if (!s.boards.length) { var d = defaultState(); s.boards = d.boards; s.activeBoardId = d.activeBoardId; }
    if (!s.boards.some(function (b) { return b.id === s.activeBoardId; })) s.activeBoardId = s.boards[0].id;
    s.folders = Array.isArray(s.folders) ? s.folders.filter(function (f) { return f && f.id; }).map(function (f) {
      return { id: f.id, name: f.name || '未命名文件夹', collapsed: !!f.collapsed, parentId: typeof f.parentId === 'string' && f.parentId ? f.parentId : null };
    }) : [];
    // 清理无效/成环的父子引用
    var folderMap = {};
    s.folders.forEach(function (f) { folderMap[f.id] = f; });
    s.folders.forEach(function (f) {
      if (f.parentId && (!folderMap[f.parentId] || f.parentId === f.id)) f.parentId = null;
    });
    s.folders.forEach(function (f) {
      var seen = {}, cur = f;
      while (cur && cur.parentId) {
        if (seen[cur.id]) { cur.parentId = null; break; }
        seen[cur.id] = true;
        cur = folderMap[cur.parentId];
      }
    });
    // 清理指向已删除文件夹的引用
    s.boards.forEach(function (b) {
      if (b.folderId && !folderMap[b.folderId]) b.folderId = null;
    });
    s.memos = Array.isArray(s.memos) ? s.memos.filter(function (m) { return m && m.id; }).map(function (m) {
      return { id: m.id, text: String(m.text || ''), done: !!m.done, createdAt: m.createdAt || now() };
    }) : [];
    return s;
  }

  function load() {
    try {
      var raw = localStorage.getItem(KEY);
      if (raw) return normalize(JSON.parse(raw));
    } catch (e) { /* ignore broken data */ }
    return normalize(defaultState());
  }

  /* 有限画板的 elements/drawings 是 pages[activePage] 的别名，
     序列化时剔除，避免同一份数据存两遍 */
  function storeBoards(list) {
    return (list || []).map(function (b) {
      if (b.mode === 'finite' && Array.isArray(b.pages) && b.pages.length) {
        var c = {};
        for (var k in b) { if (k !== 'elements' && k !== 'drawings') c[k] = b[k]; }
        return c;
      }
      return b;
    });
  }
  function boardsForStore() { return storeBoards(state.boards); }

  var offlineWarnAt = 0;
  function warnOffline() {
    if (Date.now() - offlineWarnAt < 20000) return;
    offlineWarnAt = Date.now();
    toast('未连接本地服务：改动不会写入 panel/data，请启动 server.py 后刷新页面');
  }

  function persist() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(function () {
      /* 存档只写 panel/data 分文件；整个工作台远超浏览器 5MB 配额，不再回退 localStorage */
      if (!serverSync.ready || serverSync.dead) warnOffline();
    }, 250);
    serverSave();
  }

  /* ---------------- 存档写入仓库目录 panel/data ---------------- */

  var serverSync = { timer: null, busy: false, again: false, known: {}, dead: false, ready: false, loaded: false, fails: 0 };
  var canMirror = false;      /* 存档读完后才允许写本机镜像，避免用空白默认画板覆盖 */
  var mirrorTimer = null;
  var reconnectTimer = null;
  var saveStateEl = null;

  /* ---------------- 本机镜像存档（IndexedDB，不受 5MB 限制） ----------------
     作用：刷新时如果最后一次改动还没写进 panel/data，或服务临时连不上，
     下次打开先从镜像恢复，避免「写的东西一刷新就没了」 */

  var mirrorDb = null;
  function mirrorOpen() {
    if (mirrorDb) return Promise.resolve(mirrorDb);
    return new Promise(function (resolve, reject) {
      var req = indexedDB.open('panel-autosave', 1);
      req.onupgradeneeded = function () {
        var db = req.result;
        if (!db.objectStoreNames.contains('snap')) db.createObjectStore('snap', { keyPath: 'id' });
      };
      req.onsuccess = function () { mirrorDb = req.result; resolve(mirrorDb); };
      req.onerror = function () { reject(req.error); };
    });
  }
  function mirrorWrite(entry) {
    return mirrorOpen().then(function (db) {
      return new Promise(function (resolve, reject) {
        var tx = db.transaction('snap', 'readwrite');
        tx.objectStore('snap').put(entry);
        tx.oncomplete = function () { resolve(true); };
        tx.onerror = function () { reject(tx.error); };
      });
    }).catch(function () { return false; });
  }
  function mirrorRead() {
    return mirrorOpen().then(function (db) {
      return new Promise(function (resolve, reject) {
        var tx = db.transaction('snap', 'readonly');
        var rq = tx.objectStore('snap').get('current');
        rq.onsuccess = function () { resolve(rq.result || null); };
        rq.onerror = function () { reject(rq.error); };
      });
    }).catch(function () { return null; });
  }
  var mirrorLast = 0;
  var mirrorSig = '';
  /* 内容签名：内容没变就不重复序列化/写镜像，减少大存档带来的内存抖动 */
  function mirrorSignature() {
    var parts = [];
    state.boards.forEach(function (b) { parts.push(b.id + ':' + (b.updatedAt || 0)); });
    parts.push('m' + ((state.memos || []).length));
    parts.push('a' + ((state.anchorsUpdatedAt) || 0));
    return parts.join('|');
  }
  function mirrorPayload(force) {
    var sig = mirrorSignature();
    if (!force && sig === mirrorSig) return null;
    mirrorSig = sig;
    return serverSnapshot();
  }
  function scheduleMirror() {
    if (!canMirror) return;
    /* 节流而不是防抖：连续打字时也保证每 1.2s 至少落一次本机镜像 */
    var t = now(), wait = Math.max(0, 1200 - (t - mirrorLast));
    clearTimeout(mirrorTimer);
    if (wait === 0) {
      mirrorLast = t;
      var p = mirrorPayload(false);
      if (p) mirrorWrite({ id: 'current', payload: p, savedAt: t });
    } else {
      mirrorTimer = setTimeout(function () {
        mirrorLast = now();
        var p2 = mirrorPayload(false);
        if (p2) mirrorWrite({ id: 'current', payload: p2, savedAt: mirrorLast });
      }, wait);
    }
  }
  function saveMirrorNow() {
    if (!canMirror) return;
    clearTimeout(mirrorTimer);
    var p = mirrorPayload(false);
    if (p) mirrorWrite({ id: 'current', payload: p, savedAt: now() });
  }

  function safeState(p) {
    return p && Array.isArray(p.boards) && p.boards.length ? p : null;
  }
  /* 用各画板 updatedAt 判断哪份更新 */
  function stateStamp(payload) {
    var max = 0;
    ((payload && payload.boards) || []).forEach(function (b) { if (b && b.updatedAt > max) max = b.updatedAt; });
    ((payload && payload.trashed) || []).forEach(function (b) { if (b && b.updatedAt > max) max = b.updatedAt; });
    return max;
  }

  function setSaveState(text, cls) {
    if (!saveStateEl) saveStateEl = $('#saveState');
    if (!saveStateEl) return;
    saveStateEl.textContent = text;
    saveStateEl.className = 'save-state' + (cls ? ' ' + cls : '');
  }

  /* 多标签页保护：另一个标签页保存时给提示，避免两边互相用旧内容覆盖 */
  var selfTabId = uid();
  var otherTabWarnAt = 0;
  var saveChannel = (typeof BroadcastChannel === 'function') ? new BroadcastChannel('panel-archive') : null;
  function announceSave() {
    if (!saveChannel) return;
    try { saveChannel.postMessage({ tab: selfTabId, at: now() }); } catch (e) { /* ignore */ }
  }
  if (saveChannel) {
    saveChannel.onmessage = function (ev) {
      var d = ev.data || {};
      if (!d.tab || d.tab === selfTabId) return;
      if (now() - otherTabWarnAt < 30000) return;
      otherTabWarnAt = now();
      toast('另一个标签页也在保存这份存档，可能互相覆盖；建议只保留一个标签页');
    };
  }
  function hhmm() {
    var d = new Date(), p = function (n) { return n < 10 ? '0' + n : '' + n; };
    return p(d.getHours()) + ':' + p(d.getMinutes());
  }


  function assetExt(type) {
    var t = (type || 'image/png').split('/')[1] || 'png';
    if (t === 'jpeg') t = 'jpg';
    return t.replace(/[^a-z0-9]/g, '') || 'png';
  }

  function serverSnapshot() {
    return {
      boards: boardsForStore(),
      trashed: storeBoards(state.trashed),
      folders: state.folders || [],
      activeBoardId: state.activeBoardId,
      memos: state.memos
    };
  }

  function serverSave() {
    /* 只有成功从 panel/data 载入过存档，才允许往回写，避免用浏览器里的旧副本覆盖磁盘 */
    if (!serverSync.ready || !serverSync.loaded) return;
    clearTimeout(serverSync.timer);
    serverSync.timer = setTimeout(serverFlush, 400);
  }

  var lastSavedSig = '';
  /* 存档内容签名：内容没变就跳过序列化上传（大存档 8MB 时能省下大量内存抖动） */
  function stateSignature() {
    var parts = [];
    state.boards.forEach(function (b) {
      parts.push(b.id + ':' + (b.updatedAt || 0) + ':' + ((b.elements || []).length) + ':' + ((b.pages || []).length));
    });
    (state.trashed || []).forEach(function (b) { parts.push('t' + b.id + ':' + (b.updatedAt || 0)); });
    (state.folders || []).forEach(function (f) { parts.push('f' + f.id + ':' + (f.name || '') + ':' + (f.parentId || '')); });
    (state.memos || []).forEach(function (m) { parts.push('m' + m.id + ':' + (m.done ? 1 : 0) + ':' + (m.text || '').length); });
    parts.push('a' + state.activeBoardId);
    return parts.join('|');
  }

  function serverFlush() {
    if (!serverSync.ready || !serverSync.loaded) return;
    if (serverSync.busy) { serverSync.again = true; return; }
    var flushSig = stateSignature();
    if (flushSig === lastSavedSig) return;
    serverSync.busy = true;
    setSaveState('保存中…', 'saving');
    var list = [];
    Promise.all([
      assetTx('assets', 'readonly', function (s) { return s.getAll(); }),
      assetTx('folders', 'readonly', function (s) { return s.getAll(); })
    ]).then(function (r) {
      list = r[0] || [];
      var chain = Promise.resolve();
      list.forEach(function (a) {
        if (serverSync.known[a.id]) return;
        var ext = assetExt(a.type);
        chain = chain.then(function () {
          return fetch('/api/asset?id=' + encodeURIComponent(a.id) + '&ext=' + ext, {
            method: 'POST',
            headers: { 'Content-Type': 'application/octet-stream' },
            body: a.blob
          }).then(function (res) { if (res.ok) serverSync.known[a.id] = a.id + '.' + ext; });
        });
      });
      return chain.then(function () {
        var index = list.filter(function (a) { return !!serverSync.known[a.id]; }).map(function (a) {
          return { id: a.id, name: a.name, folderId: a.folderId || null, createdAt: a.createdAt || 0, type: a.type, file: serverSync.known[a.id] };
        });
        return fetch('/api/data', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ payload: serverSnapshot(), assetFolders: r[1] || [], assets: index })
        });
      });
    }).then(function (res) {
      serverSync.dead = !!(res && res.ok === false);
    }).catch(function () {
      serverSync.dead = true;
    }).then(function () {
      serverSync.busy = false;
      if (serverSync.dead) {
        serverSync.fails = (serverSync.fails || 0) + 1;
        setSaveState('保存失败，重试中', 'fail');
        /* 服务临时不可用时自动重试，避免改动一直写不进磁盘 */
        clearTimeout(reconnectTimer);
        var wait = Math.min(30000, 4000 * Math.pow(2, Math.min(3, serverSync.fails - 1)));
        reconnectTimer = setTimeout(function () {
          if (serverSync.loaded) serverFlush();
        }, wait);
      } else {
        serverSync.fails = 0;
        lastSavedSig = flushSig;
        setSaveState('已保存 ' + hhmm());
        saveMirrorNow();
        announceSave();
      }
      if (serverSync.again) { serverSync.again = false; serverFlush(); }
    });
  }

  /* 打开页面时优先读取仓库里的存档，并恢复截图库图片 */
  function finishBoot() {
    var mask = $('#bootMask');
    if (mask) mask.hidden = true;
  }
  function bootFail() {
    var mask = $('#bootMask'), text = $('#bootText'), retry = $('#bootRetry');
    if (mask) mask.hidden = false;
    if (text) text.textContent = '载入失败：没有连上本地服务，请运行 panel/server.py 后重试';
    if (retry) { retry.hidden = false; retry.onclick = function () { location.reload(); }; }
    setSaveState('未连接', 'fail');
  }

  function restoreServerAssets(data) {
    serverSync.known = {};
    (data.assets || []).forEach(function (a) {
      if (a && a.id) serverSync.known[a.id] = a.file || (a.id + '.' + assetExt(a.type));
    });
    return Promise.all([
      Promise.all((data.assetFolders || []).map(function (f) { return assetTx('folders', 'readwrite', function (s) { return s.put(f); }); })),
      Promise.all((data.assets || []).map(function (a) {
        if (!a || !a.id) return null;
        return assetTx('assets', 'readonly', function (s) { return s.get(a.id); }).then(function (exist) {
          if (exist || !a.file) return null;
          return fetch('/data/assets/' + encodeURIComponent(a.file)).then(function (res) { return res.ok ? res.blob() : null; }).then(function (blob) {
            if (!blob) return null;
            return assetTx('assets', 'readwrite', function (s) { return s.put({ id: a.id, name: a.name, folderId: a.folderId || null, createdAt: a.createdAt || now(), type: a.type || blob.type, blob: blob }); });
          });
        });
      }))
    ]);
  }

  /* 磁盘存档 + 本机镜像 二选一（谁更新用谁）；读不到磁盘时用镜像兜底，
     避免刷新后看到空白画板，也避免在空白画板上写字被覆盖 */
  function serverBoot() {
    var serverP = Promise.race([
      fetch('/api/data', { cache: 'no-store' }).then(function (res) {
        if (!res.ok) throw new Error('no data');
        return res.json();
      }),
      new Promise(function (resolve) { setTimeout(function () { resolve(null); }, 15000); })
    ]).catch(function () { return null; });

    Promise.all([serverP, mirrorRead()]).then(function (r) {
      var data = r[0], mirror = r[1];
      var sp = data ? safeState(data.payload) : null;
      var mp = mirror ? safeState(mirror.payload) : null;
      if (!sp && !mp) { bootFail(); return; }
      var useMirror = !!(mp && sp && stateStamp(mp) > stateStamp(sp) + 500);
      var chosen = sp ? (useMirror ? mp : sp) : mp;
      var assetP = sp ? restoreServerAssets(data) : Promise.resolve();
      assetP.then(function () {
        state = normalize(chosen);
        /* 存档已经在磁盘分文件保存，清掉旧的浏览器缓存副本，释放 5MB 配额 */
        try { localStorage.removeItem(KEY); } catch (e) { /* ignore */ }
        selection = null;
        editingId = null;
        /* 读到磁盘存档才允许回写；只从镜像恢复时先不动磁盘，等重连 */
        serverSync.loaded = !!sp;
        serverSync.ready = true;
        if (sp) serverSync.dead = false;
        canMirror = true;
        finishBoot();
        renderAll();
        if (sp) {
          toast(useMirror ? '已恢复本机较新的修改，并写回存档' : '已从 panel/data 载入存档');
          setSaveState('已保存');
          if (useMirror) serverFlush();
          else {
            lastSavedSig = stateSignature();
            if (!mp) scheduleMirror();
            assetTx('assets', 'readonly', function (s) { return s.getAllKeys(); }).then(function (ids) {
              // 磁盘已有同一份画板时不反复上传；仍补同步本机独有的素材。
              if ((ids || []).some(function (id) { return !serverSync.known[id]; })) {
                lastSavedSig = '';
                serverFlush();
              }
            }).catch(function () {});
          }
        } else {
          toast('未连接本地服务：已载入本机缓存，连上后会自动写回');
          setSaveState('本机缓存', 'fail');
          scheduleReconnect();
        }
      }).catch(function () { bootFail(); });
    });
  }

  /* 从镜像启动时，等本地服务恢复再写回磁盘 */
  function scheduleReconnect() {
    clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(function () {
      if (serverSync.loaded) return;
      fetch('/api/data', { cache: 'no-store' }).then(function (res) {
        if (!res.ok) throw new Error('no');
        return res.json();
      }).then(function (data) {
        var sp = safeState(data && data.payload);
        if (!sp) throw new Error('empty');
        if (stateStamp(sp) > stateStamp(serverSnapshot()) + 500) {
          /* 磁盘上是更新的内容，以磁盘为准 */
          state = normalize(sp);
          renderAll();
        }
        serverSync.dead = false;
        serverSync.loaded = true;
        serverFlush();
        toast('已重新连接本地服务，改动已写回 panel/data');
      }).catch(function () { scheduleReconnect(); });
    }, 7000);
  }

  function markDirty(board) {
    var b = board || currentBoard();
    if (b) b.updatedAt = Math.max(now(), (b.updatedAt || 0) + 1);
    scheduleMirror();
    persist();
  }

  function currentBoard() {
    for (var i = 0; i < state.boards.length; i++) {
      if (state.boards[i].id === state.activeBoardId) return state.boards[i];
    }
    return state.boards[0];
  }

  /* 大图（data: 内联 base64）不复制进每份撤销快照：
     快照里只放一个占位符，真实字符串存在 srcPool 里共享一份，
     否则每份快照都会复制几 MB 的图片内容，几十份就把内存顶爆 */
  var srcPool = new Map();
  var srcKeys = new Map();
  var srcSeq = 0;
  var pooledChars = 0;
  function poolSrc(src, refs) {
    var k = srcKeys.get(src);
    if (!k) {
      k = '§img' + (++srcSeq);
      srcKeys.set(src, k);
      srcPool.set(k, { src: src, count: 0 });
      pooledChars += src.length;
    }
    if (!refs.has(k)) {
      refs.add(k);
      srcPool.get(k).count++;
    }
    return k;
  }
  function releaseSnapshot(snap) {
    snap.refs.forEach(function (k) {
      var entry = srcPool.get(k);
      if (--entry.count !== 0) return;
      pooledChars -= entry.src.length;
      srcKeys.delete(entry.src);
      srcPool.delete(k);
    });
  }
  function expandSrc(el) {
    if (el && typeof el.src === 'string' && el.src.indexOf('§img') === 0) {
      var entry = srcPool.get(el.src);
      el.src = entry ? entry.src : '';
    }
  }
  function expandSrcAll(list) {
    (list || []).forEach(function (el) { expandSrc(el); });
  }

  function snapshotJSON() {
    /* 视图位置和缩放不属于内容编辑，不进入撤销历史 */
    var refs = new Set();
    var json = JSON.stringify({ boards: boardsForStore(), trashed: storeBoards(state.trashed), folders: state.folders || [] }, function (key, value) {
      if (key === 'view') return undefined;
      if (key === 'src' && typeof value === 'string' && value.length > 1024) return poolSrc(value, refs);
      return value;
    });
    return { json: json, refs: refs };
  }

  function applySnapshot(entry) {
    var views = {};
    state.boards.forEach(function (b) { views[b.id] = b.view; });
    var snap = JSON.parse(entry.json);
    state.boards = snap.boards || [];
    state.trashed = Array.isArray(snap.trashed) ? snap.trashed : [];
    state.folders = Array.isArray(snap.folders) ? snap.folders : [];
    if (!state.boards.length) return;
    state.boards.forEach(function (b) {
      b.view = views[b.id] || { x: 60, y: 60, scale: 1 };
      expandSrcAll(b.elements);
      (b.pages || []).forEach(function (p) { expandSrcAll(p.elements); });
    });
    state.trashed.forEach(function (b) {
      expandSrcAll(b.elements);
      (b.pages || []).forEach(function (p) { expandSrcAll(p.elements); });
    });
    if (!state.boards.some(function (b) { return b.id === state.activeBoardId; })) {
      state.activeBoardId = state.boards[0].id;
    }
    state.boards.forEach(syncPageAlias);
  }

  function updateHistoryBtns() {
    var canUndo = history.length > 0;
    var canRedo = future.length > 0;
    ['undoBtn', 'brushUndo'].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.disabled = !canUndo;
    });
    ['redoBtn', 'brushRedo'].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.disabled = !canRedo;
    });
  }

  var HISTORY_MAX_ENTRIES = 30;
  var HISTORY_MAX_CHARS = 12 * 1024 * 1024;
  var HISTORY_IMAGE_MAX_CHARS = 48 * 1024 * 1024;

  function trimHistory() {
    var total = history.concat(future).reduce(function (sum, entry) { return sum + entry.json.length; }, 0);
    // 两个栈共用预算；大图只算一次，超过预算时仍保留最近的一步。
    while (history.length + future.length > 1 &&
           (history.length + future.length > HISTORY_MAX_ENTRIES || total > HISTORY_MAX_CHARS || pooledChars > HISTORY_IMAGE_MAX_CHARS)) {
      var oldest = (history.length >= future.length ? history : future).shift();
      total -= oldest.json.length;
      releaseSnapshot(oldest);
    }
  }

  function pushHistory() {
    var snap = snapshotJSON();
    var previous = history[history.length - 1];
    if (previous && previous.json === snap.json) {
      releaseSnapshot(snap);
      if (!future.length) return;
    } else {
      history.push(snap);
    }
    future.forEach(releaseSnapshot);
    future.length = 0;
    trimHistory();
    updateHistoryBtns();
  }

  function undo() {
    if (!history.length) return;
    future.push(snapshotJSON());
    var entry = history.pop();
    applySnapshot(entry);
    releaseSnapshot(entry);
    trimHistory();
    selection = null;
    editingId = null;
    renderAll();
    persist();
    updateHistoryBtns();
  }

  function redo() {
    if (!future.length) return;
    history.push(snapshotJSON());
    var entry = future.pop();
    applySnapshot(entry);
    releaseSnapshot(entry);
    trimHistory();
    selection = null;
    editingId = null;
    renderAll();
    persist();
    updateHistoryBtns();
  }

  /* ------------------------------ render ------------------------------ */

  function renderAll() {
    renderSidebar();
    renderTitle();
    renderCanvas();
    renderMemos();
    renderSelbar();
    renderPageBar();
    updateHistoryBtns();
    renderAnchorPanel();
  }

  /* 文件夹自动聚焦重命名（新建后） */
  var focusFolderId = null;

  function enterFolderRename(el, f) {
    el.setAttribute('contenteditable', 'true');
    el.focus();
    var r = document.createRange();
    r.selectNodeContents(el);
    var sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(r);
  }

  function makeBoardItem(b, inFolder, depth) {
    var item = document.createElement('div');
    item.className = 'board-item' + (b.id === state.activeBoardId ? ' active' : '') + (inFolder ? ' in-folder' : '');
    item.dataset.id = b.id;
    if (inFolder && depth > 1) item.style.marginLeft = (20 + (depth - 1) * 14) + 'px';

    var dot = document.createElement('div');
    dot.className = 'board-dot';

    var meta = document.createElement('div');
    meta.className = 'board-meta';
    var name = document.createElement('span');
    name.className = 'board-name';
    name.textContent = b.name;
    name.title = b.name + '（双击重命名）';
    var sub = document.createElement('span');
    sub.className = 'board-sub';
    var modeTag = b.mode === 'finite'
      ? '有限页 · ' + (Array.isArray(b.pages) ? b.pages.length : 1) + ' 页'
      : '无限';
    sub.textContent = b.elements.length + ' 个元素 · ' + modeTag;
    meta.appendChild(name);
    meta.appendChild(sub);

    var move = document.createElement('button');
    move.className = 'board-move';
    move.textContent = '📁';
    move.title = '移动到文件夹';

    var del = document.createElement('button');
    del.className = 'board-del';
    del.textContent = '×';
    del.title = '移到回收站';

    item.appendChild(dot);
    item.appendChild(meta);
    item.appendChild(move);
    item.appendChild(del);

    item.addEventListener('click', function (e) {
      if (e.target === del || e.target === move) return;
      if (name.getAttribute('contenteditable') === 'true') return;
      switchBoard(b.id);
    });

    /* 拖动画板：拖到文件夹上就移进去，拖到列表空白处就移出来 */
    item.draggable = true;
    item.addEventListener('dragstart', function (e) {
      if (name.getAttribute('contenteditable') === 'true') { e.preventDefault(); return; }
      e.dataTransfer.setData('text/panel-board', b.id);
      e.dataTransfer.effectAllowed = 'move';
      item.classList.add('dragging');
    });
    item.addEventListener('dragend', function () {
      item.classList.remove('dragging');
      clearBoardDrop();
    });

    del.addEventListener('click', function (e) {
      e.stopPropagation();
      deleteBoard(b.id);
    });

    move.addEventListener('click', function (e) {
      e.stopPropagation();
      openFolderMenu(move, b.id);
    });

    name.addEventListener('dblclick', function (e) {
      e.stopPropagation();
      enterFolderRename(name, b);
    });

    function commitName() {
      name.setAttribute('contenteditable', 'false');
      var v = name.textContent.trim() || '未命名画板';
      if (v !== b.name) {
        pushHistory();
        b.name = v;
        b.updatedAt = now();
        if (b.id === state.activeBoardId) boardTitle.value = v;
        persist();
        renderSidebar();
      } else {
        name.textContent = b.name;
      }
    }

    name.addEventListener('blur', commitName);
    name.addEventListener('keydown', function (e) {
      if (e.key === 'Enter') { e.preventDefault(); name.blur(); }
      if (e.key === 'Escape') { name.textContent = b.name; name.blur(); }
    });

    return item;
  }

  function makeFolderBlock(f, depth) {
    depth = depth || 0;
    var wrap = document.createElement('div');
    wrap.className = 'folder-block';
    if (depth) wrap.style.marginLeft = (depth * 14) + 'px';

    var head = document.createElement('div');
    head.className = 'folder-head';

    var caret = document.createElement('span');
    caret.className = 'folder-caret';
    caret.textContent = f.collapsed ? '▸' : '▾';

    var ico = document.createElement('span');
    ico.className = 'folder-ico';
    ico.textContent = '📁';

    var meta = document.createElement('div');
    meta.className = 'board-meta';
    var name = document.createElement('span');
    name.className = 'folder-name';
    name.dataset.fid = f.id;
    name.textContent = f.name;
    name.title = '双击重命名';
    var sub = document.createElement('span');
    sub.className = 'board-sub';
    var kids = state.boards.filter(function (b) { return b.folderId === f.id; });
    var subs = (state.folders || []).filter(function (x) { return x.parentId === f.id; });
    sub.textContent = kids.length + ' 画板' + (subs.length ? ' · ' + subs.length + ' 子文件夹' : '');
    meta.appendChild(name);
    meta.appendChild(sub);

    var move = document.createElement('button');
    move.className = 'folder-rename';
    move.textContent = '📁';
    move.title = '移动到文件夹 / 新建子文件夹';

    var rename = document.createElement('button');
    rename.className = 'folder-rename';
    rename.textContent = '✎';
    rename.title = '重命名文件夹';

    var del = document.createElement('button');
    del.className = 'board-del';
    del.textContent = '×';
    del.title = '删除文件夹（画板会移出）';

    head.appendChild(caret);
    head.appendChild(ico);
    head.appendChild(meta);
    head.appendChild(move);
    head.appendChild(rename);
    head.appendChild(del);
    wrap.appendChild(head);

    /* 子项始终构建，折叠只切换显隐，避免重渲染打断双击重命名 */
    var kidsBox = document.createElement('div');
    kidsBox.className = 'folder-kids';
    if (f.collapsed) kidsBox.hidden = true;
    if (!kids.length && !subs.length) {
      var empty = document.createElement('div');
      empty.className = 'folder-empty';
      empty.textContent = '空文件夹 · 点 📁 建子文件夹或移入画板';
      kidsBox.appendChild(empty);
    } else {
      subs.forEach(function (sf) { kidsBox.appendChild(makeFolderBlock(sf, depth + 1)); });
      kids.forEach(function (b) { kidsBox.appendChild(makeBoardItem(b, true, depth + 1)); });
    }
    wrap.appendChild(kidsBox);

    /* 文件夹作为画板的放置目标 */
    wrap.addEventListener('dragover', function (e) {
      if (!e.dataTransfer || Array.prototype.indexOf.call(e.dataTransfer.types || [], 'text/panel-board') < 0) return;
      e.preventDefault();
      e.stopPropagation();
      e.dataTransfer.dropEffect = 'move';
      clearBoardDrop();
      wrap.classList.add('drop-target');
    });
    wrap.addEventListener('dragleave', function (e) {
      if (!wrap.contains(e.relatedTarget)) wrap.classList.remove('drop-target');
    });
    wrap.addEventListener('drop', function (e) {
      var id = e.dataTransfer && e.dataTransfer.getData('text/panel-board');
      if (!id) return;
      e.preventDefault();
      e.stopPropagation();
      clearBoardDrop();
      moveBoardToFolder(id, f.id);
    });

    var clickTimer = null;
    head.addEventListener('click', function (e) {
      if (e.target === del || e.target === rename || e.target === move) return;
      if (name.getAttribute('contenteditable') === 'true') return;
      if (e.detail > 1) { clearTimeout(clickTimer); return; }
      clickTimer = setTimeout(function () {
        f.collapsed = !f.collapsed;
        caret.textContent = f.collapsed ? '▸' : '▾';
        kidsBox.hidden = !!f.collapsed;
        persist();
      }, 200);
    });

    rename.addEventListener('click', function (e) {
      e.stopPropagation();
      enterFolderRename(name, f);
    });

    move.addEventListener('click', function (e) {
      e.stopPropagation();
      openMoveFolderMenu(move, f.id);
    });

    del.addEventListener('click', function (e) {
      e.stopPropagation();
      deleteFolder(f.id);
    });

    name.addEventListener('dblclick', function (e) {
      e.stopPropagation();
      enterFolderRename(name, f);
    });

    function commitName() {
      name.setAttribute('contenteditable', 'false');
      var v = name.textContent.trim() || '未命名文件夹';
      if (v !== f.name) {
        pushHistory();
        f.name = v;
        persist();
        renderSidebar();
      } else {
        name.textContent = f.name;
      }
    }

    name.addEventListener('blur', commitName);
    name.addEventListener('keydown', function (e) {
      if (e.key === 'Enter') { e.preventDefault(); name.blur(); }
      if (e.key === 'Escape') { name.textContent = f.name; name.blur(); }
    });

    return wrap;
  }

  function renderSidebar() {
    boardCount.textContent = state.boards.length;
    var tc = document.getElementById('trashCount');
    if (tc) { tc.textContent = (state.trashed || []).length; tc.hidden = !(state.trashed || []).length; }
    boardList.innerHTML = '';
    (state.folders || []).forEach(function (f) {
      if (f.parentId) return;
      boardList.appendChild(makeFolderBlock(f, 0));
    });
    state.boards.filter(function (b) { return !b.folderId; }).forEach(function (b) {
      boardList.appendChild(makeBoardItem(b, false));
    });
    if (focusFolderId) {
      var el = boardList.querySelector('.folder-name[data-fid="' + focusFolderId + '"]');
      var f = state.folders.filter(function (x) { return x.id === focusFolderId; })[0];
      focusFolderId = null;
      if (el && f) enterFolderRename(el, f);
    }
  }

  /* ---------------- 画板拖进文件夹 ---------------- */

  function clearBoardDrop() {
    if (!boardList) return;
    Array.prototype.forEach.call(boardList.querySelectorAll('.drop-target'), function (n) { n.classList.remove('drop-target'); });
  }

  function moveBoardToFolder(boardId, folderId) {
    var b = null;
    state.boards.forEach(function (x) { if (x.id === boardId) b = x; });
    if (!b) return;
    folderId = folderId || null;
    if ((b.folderId || null) === folderId) return;
    if (folderId) {
      var f = (state.folders || []).filter(function (x) { return x.id === folderId; })[0];
      if (!f) return;
      f.collapsed = false;
    }
    pushHistory();
    b.folderId = folderId;
    b.updatedAt = now();
    persist();
    renderSidebar();
    toast(folderId ? '已移入「' + ((state.folders.filter(function (x) { return x.id === folderId; })[0] || {}).name || '文件夹') + '」' : '已移出文件夹');
  }

  if (boardList) {
    boardList.addEventListener('dragover', function (e) {
      if (!e.dataTransfer || Array.prototype.indexOf.call(e.dataTransfer.types || [], 'text/panel-board') < 0) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = 'move';
    });
    boardList.addEventListener('drop', function (e) {
      var id = e.dataTransfer && e.dataTransfer.getData('text/panel-board');
      if (!id) return;
      e.preventDefault();
      clearBoardDrop();
      moveBoardToFolder(id, null);
    });
  }

  function renderTitle() {
    var b = currentBoard();
    boardTitle.value = b.name;
    var badge = $('#modeBadge');
    if (badge) {
      if (b.mode === 'finite') {
        badge.textContent = '有限页 · ' + (Array.isArray(b.pages) ? b.pages.length : 1) + ' 页';
        badge.className = 'mode-badge finite';
      } else {
        badge.textContent = '无限画板';
        badge.className = 'mode-badge infinite';
      }
    }
  }

  function renderCanvas() {
    var b = currentBoard();
    editingId = null;
    canvas.innerHTML = '';
    // 有限画板：先插白色页背景
    if (b.mode === 'finite' && b.pageSize) {
      var sheet = document.createElement('div');
      sheet.className = 'page-sheet';
      sheet.style.width = b.pageSize.w + 'px';
      sheet.style.height = b.pageSize.h + 'px';
      canvas.appendChild(sheet);
    }
    var vr = viewportWorldRect();
    b.elements.forEach(function (el) {
      if (selection === el.id || isElVisible(el, vr)) {
        canvas.appendChild(buildEl(el));
      }
    });
    applyView();
    hint.hidden = b.elements.length > 0;
    if (selection && !b.elements.some(function (e) { return e.id === selection; })) selection = null;
    $$('.el', canvas).forEach(function (n) {
      if (n.dataset.id === selection) n.classList.add('sel');
    });
    if (lasso.active) {
      applyLassoClasses();
      updateLassoBar();
    }
    renderSelbar();
  }

  /* 生成背景图案（用于 infinite 的 stage 或 finite 的 page-sheet）
     size 和 position 用于 infinite（跟 world 坐标走），finite 只返回 image */
  function bgCSS(bg, scale) {
    var size = 24 * (scale || 1);
    switch (bg) {
      case 'grid':
        return {
          image: 'linear-gradient(to right, #d7d3c8 1px, transparent 1px), linear-gradient(to bottom, #d7d3c8 1px, transparent 1px)',
          size: size + 'px ' + size + 'px',
        };
      case 'line':
        return {
          image: 'linear-gradient(to bottom, #dfe0e4 1px, transparent 1px)',
          size: size + 'px ' + size + 'px',
        };
      case 'dot':
        return {
          image: 'radial-gradient(circle, #d8d4ca 1.1px, transparent 1.2px)',
          size: size + 'px ' + size + 'px',
        };
      default: // blank
        return { image: 'none', size: 'auto' };
    }
  }

  function applyView() {
    var v = currentBoard().view;
    var b = currentBoard();
    canvas.style.transform = 'translate(' + v.x + 'px, ' + v.y + 'px) scale(' + v.scale + ')';
    if (paintCanvas) {
      /* paintCanvas 铺满视口，世界→屏幕的平移/缩放只在 ctx 里做一次，
         若这里再加 CSS transform 会导致笔迹双重缩放、位置偏移 */
      paintCanvas.style.transform = 'none';
      resizePaintCanvas();
    }
    var bg = bgCSS(b.bg, v.scale);
    if (b.mode === 'finite' && b.pageSize) {
      stage.classList.add('finite-mode');
      stage.style.backgroundSize = 'auto';
      stage.style.backgroundPosition = '0 0';
      stage.style.backgroundImage = 'none';
      var sheet = canvas.querySelector('.page-sheet');
      if (sheet) {
        sheet.style.backgroundImage = bg.image;
        sheet.style.backgroundSize = bg.size;
      }
    } else {
      stage.classList.remove('finite-mode');
      stage.style.backgroundImage = bg.image;
      stage.style.backgroundSize = bg.size;
      stage.style.backgroundPosition = v.x + 'px ' + v.y + 'px';
    }
    zoomLabel.textContent = Math.round(v.scale * 100) + '%';
    /* 图形只有描边可点：命中区宽度按当前缩放反向换算，屏幕上约 14px */
    $$('.el.el-shape .shape-hit', canvas).forEach(function (p) {
      p.setAttribute('stroke-width', String(14 / (v.scale || 1)));
    });
    /* 锚点按钮两种画板都显示：有限页锚点会记住所在页 */
    if (anchorBtn) anchorBtn.hidden = false;
    cullCanvasDOM();
    if (paintCanvas) drawPaint();
  }

  /* ---------------- 画笔渲染 ---------------- */
  function resizePaintCanvas() {
    if (!paintCanvas) return;
    var r = stage.getBoundingClientRect();
    var dpr = window.devicePixelRatio || 1;
    var oldW = paintCanvas.width, oldH = paintCanvas.height;
    if (Math.abs(oldW - r.width * dpr) > 1 || Math.abs(oldH - r.height * dpr) > 1) {
      paintCanvas.width = Math.round(r.width * dpr);
      paintCanvas.height = Math.round(r.height * dpr);
      paintCanvas.style.width = r.width + 'px';
      paintCanvas.style.height = r.height + 'px';
      drawPaint();
    }
  }

  function drawPaint() {
    if (!paintCanvas || !paintCtx) return;
    var v = currentBoard().view;
    var dpr = window.devicePixelRatio || 1;
    /* 用单位矩阵整块清空，避免残留旧笔迹 */
    paintCtx.setTransform(1, 0, 0, 1, 0, 0);
    paintCtx.clearRect(0, 0, paintCanvas.width, paintCanvas.height);
    paintCtx.setTransform(dpr * v.scale, 0, 0, dpr * v.scale, dpr * v.x, dpr * v.y);

    var strokes = currentBoard().drawings || [];
    // 正在画的 stroke（还没进 drawings）临时也画上去
    if (brushState.stroke) strokes = strokes.concat([brushState.stroke]);

    for (var i = 0; i < strokes.length; i++) {
      var s = strokes[i];
      if (!s.points || !s.points.length) continue;
      if (s.tool === 'eraser') {
        paintCtx.globalCompositeOperation = 'destination-out';
      } else {
        paintCtx.globalCompositeOperation = 'source-over';
      }
      paintCtx.strokeStyle = s.tool === 'eraser' ? 'rgba(0,0,0,1)' : (s.color || '#1c2130');
      paintCtx.lineWidth = (s.width || 2);
      paintCtx.lineCap = 'round';
      paintCtx.lineJoin = 'round';
      if (s.points.length === 1) {
        // 单点
        var p = s.points[0];
        paintCtx.beginPath();
        paintCtx.arc(p.x, p.y, (s.width || 2) / 2, 0, Math.PI * 2);
        paintCtx.fillStyle = s.tool === 'eraser' ? 'rgba(0,0,0,1)' : (s.color || '#1c2130');
        paintCtx.fill();
      } else {
        paintCtx.beginPath();
        paintCtx.moveTo(s.points[0].x, s.points[0].y);
        for (var j = 1; j < s.points.length; j++) {
          paintCtx.lineTo(s.points[j].x, s.points[j].y);
        }
        paintCtx.stroke();
      }
    }
    paintCtx.globalCompositeOperation = 'source-over';

    /* 橡皮擦除范围指示圈（世界坐标，随缩放同步） */
    if (brushState.active && brushState.tool === 'eraser' && brushState.hover) {
      var hr = Math.max(0.5, brushState.eraserWidth / 2);
      paintCtx.beginPath();
      paintCtx.arc(brushState.hover.x, brushState.hover.y, hr, 0, Math.PI * 2);
      paintCtx.lineWidth = 2 / v.scale;
      paintCtx.strokeStyle = 'rgba(255,255,255,.92)';
      paintCtx.stroke();
      paintCtx.beginPath();
      paintCtx.arc(brushState.hover.x, brushState.hover.y, hr, 0, Math.PI * 2);
      paintCtx.lineWidth = 1 / v.scale;
      paintCtx.strokeStyle = 'rgba(28,33,48,.85)';
      paintCtx.stroke();
    }

    drawLassoOverlay();
  }

  /* ---------------- 画笔交互 ---------------- */
  function enterBrushMode() {
    if (lasso.active) exitLassoMode();
    if (!paintCanvas) { paintCanvas = document.getElementById('paintCanvas'); paintCtx = paintCanvas.getContext('2d'); }
    bindPaintCanvasEvents();
    brushState.active = true;
    brushState.stroke = null;
    brushState.hover = null;
    pendingShape = null;
    stage.classList.remove('shape-mode');
    paintCanvas.classList.add('active');
    paintCanvas.pointerEvents = 'auto';
    paintCanvas.style.pointerEvents = 'auto';
    canvas.style.pointerEvents = 'none';
    $('#brushbar').hidden = false;
    $('#brushBtn').classList.add('primary');
    select(null);
    hint.hidden = true;
    syncToolActive();
    resizePaintCanvas();
    setBrushTool(brushState.tool);
  }
  function exitBrushMode() {
    brushState.active = false;
    brushState.stroke = null;
    brushState.hover = null;
    paintCanvas.classList.remove('active');
    paintCanvas.style.cursor = '';
    paintCanvas.pointerEvents = 'none';
    paintCanvas.style.pointerEvents = 'none';
    canvas.style.pointerEvents = '';
    $('#brushbar').hidden = true;
    $('#brushBtn').classList.remove('primary');
    syncToolActive();
  }

  /* 画笔和橡皮各自保存大小，切换工具时同步滑杆与按下尺寸 */
  function currentBrushWidth() {
    return brushState.tool === 'eraser' ? brushState.eraserWidth : brushState.width;
  }
  function setBrushTool(tool) {
    brushState.tool = tool === 'eraser' ? 'eraser' : 'brush';
    brushState.hover = null;
    $$('#brushbar [data-tool]').forEach(function (b) {
      b.classList.toggle('active', b.dataset.tool === brushState.tool);
    });
    $$('#brushbar [data-size]').forEach(function (g) {
      g.hidden = g.dataset.size !== brushState.tool;
    });
    if (paintCanvas) {
      paintCanvas.style.cursor = brushState.tool === 'eraser' ? 'none' : 'crosshair';
      drawPaint();
    }
    syncBrushSubUI();
  }
  function setActiveBrushWidth(v) {
    if (brushState.tool === 'eraser') {
      brushState.eraserWidth = clamp(v, 4, 80);
      $('#eraserW').value = brushState.eraserWidth;
      $('#eraserWLabel').textContent = brushState.eraserWidth + 'px';
    } else {
      brushState.width = clamp(v, 1, 30);
      $('#brushW').value = brushState.width;
      $('#brushWLabel').textContent = brushState.width + 'px';
    }
    syncBrushSubUI();
    if (!brushState.stroke) drawPaint();
  }

  // pointerdown 起笔
  /* 橡皮指示圈移动时按帧合并重绘，避免高频重绘整层 */
  var hoverRaf = 0;
  function scheduleHoverPaint() {
    if (hoverRaf) return;
    hoverRaf = requestAnimationFrame(function () { hoverRaf = 0; drawPaint(); });
  }
  function onBrushDown(e) {
    if (!brushState.active || e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    var p = screenToWorld(e.clientX, e.clientY);
    if (brushState.tool === 'eraser') brushState.hover = p;
    brushState.stroke = {
      tool: brushState.tool,
      color: brushState.color,
      width: currentBrushWidth(),
      points: [p]
    };
    try { paintCanvas.setPointerCapture(e.pointerId); } catch (_) {}
    pushHistory();
    drawPaint();
    if (brushState.tool === 'eraser' && eraseShapesAt(p, brushState.eraserWidth / 2)) {
      renderCanvas();
      markDirty();
    }
  }
  function onBrushMove(e) {
    if (!brushState.active) return;
    /* 橡皮：无论是否按下都更新指示圈位置 */
    if (brushState.tool === 'eraser') {
      brushState.hover = screenToWorld(e.clientX, e.clientY);
      if (!brushState.stroke) { scheduleHoverPaint(); return; }
    }
    if (!brushState.stroke) return;
    /* 真实 pointermove 的 e.button 常为 -1（无按键状态变化），
       不能用 button 判断；用 buttons 位掩码判断左键是否仍按下 */
    if (e.pointerType === 'mouse' && typeof e.buttons === 'number' && e.buttons === 0) {
      onBrushUp(e);
      return;
    }
    e.preventDefault();
    e.stopPropagation();

    /* 合并浏览器在一帧内积压的移动点，保证线条连续 */
    var evts = [e];
    if (typeof e.getCoalescedEvents === 'function') {
      var ce = e.getCoalescedEvents();
      if (ce && ce.length) evts = ce;
    }
    var pts = brushState.stroke.points, erasedShape = false;
    for (var i = 0; i < evts.length; i++) {
      var p = screenToWorld(evts[i].clientX, evts[i].clientY);
      var last = pts[pts.length - 1];
      if (last && Math.abs(last.x - p.x) < 0.01 && Math.abs(last.y - p.y) < 0.01) continue;
      pts.push(p);
      if (brushState.tool === 'eraser' && eraseShapesAt(p, brushState.eraserWidth / 2)) erasedShape = true;
    }
    if (erasedShape) { renderCanvas(); markDirty(); }
    drawPaint();
  }
  function pointNearStroke(p, stroke, radius) {
    var pts = stroke.points;
    for (var i = 0; i < pts.length; i++) {
      var a = pts[i];
      var z = pts[Math.min(i + 1, pts.length - 1)];
      var vx = z.x - a.x, vy = z.y - a.y;
      var len2 = vx * vx + vy * vy;
      var u = len2 ? ((p.x - a.x) * vx + (p.y - a.y) * vy) / len2 : 0;
      u = Math.max(0, Math.min(1, u));
      var dx = a.x + vx * u - p.x, dy = a.y + vy * u - p.y;
      if (dx * dx + dy * dy <= radius * radius) return true;
    }
    return false;
  }

  /* ---------- 橡皮擦除图形元素（矩形/圆形/直线/箭头） ---------- */
  function distToSegment(px, py, ax, ay, bx, by) {
    var vx = bx - ax, vy = by - ay, len2 = vx * vx + vy * vy;
    var u = len2 ? ((px - ax) * vx + (py - ay) * vy) / len2 : 0;
    u = Math.max(0, Math.min(1, u));
    var dx = ax + vx * u - px, dy = ay + vy * u - py;
    return Math.sqrt(dx * dx + dy * dy);
  }
  function shapeHit(el, p, radius) {
    var r = radius + (el.lineWidth || 2) / 2;
    var x1 = el.x, y1 = el.y, x2 = el.x + el.w, y2 = el.y + el.h;
    var filled = el.fill && el.fill !== 'transparent' && el.fill !== 'none';
    if (el.shape === 'ellipse') {
      var rx = el.w / 2, ry = el.h / 2;
      if (rx <= 0 || ry <= 0) return false;
      var ex = (p.x - (x1 + rx)) / rx, ey = (p.y - (y1 + ry)) / ry;
      var d = Math.sqrt(ex * ex + ey * ey);
      var tol = r / Math.max(0.001, Math.min(rx, ry));
      return Math.abs(d - 1) <= tol || (filled && d <= 1);
    }
    if (el.shape === 'line' || el.shape === 'arrow') {
      var ax = el.directionX < 0 ? x2 : x1, ay = el.directionY < 0 ? y2 : y1;
      var bx = el.directionX < 0 ? x1 : x2, by = el.directionY < 0 ? y1 : y2;
      return distToSegment(p.x, p.y, ax, ay, bx, by) <= r;
    }
    if (p.x < x1 - r || p.x > x2 + r || p.y < y1 - r || p.y > y2 + r) return false;
    if (filled) return true;
    return Math.abs(p.x - x1) <= r || Math.abs(p.x - x2) <= r || Math.abs(p.y - y1) <= r || Math.abs(p.y - y2) <= r;
  }
  function eraseShapesAt(p, radius) {
    var b = currentBoard(), removed = 0;
    for (var i = b.elements.length - 1; i >= 0; i--) {
      var el = b.elements[i];
      if (el.type !== 'shape' || !shapeHit(el, p, radius)) continue;
      b.elements.splice(i, 1);
      if (selection === el.id) selection = null;
      removed++;
    }
    return removed;
  }

  function eraseBrushStroke(stroke, eraser) {
    var dense = [];
    var step = Math.max(1, (eraser.width || 2) / 4);
    for (var i = 0; i < stroke.points.length; i++) {
      var a = stroke.points[i];
      var z = stroke.points[Math.min(i + 1, stroke.points.length - 1)];
      var dist = Math.hypot(z.x - a.x, z.y - a.y);
      var count = i === stroke.points.length - 1 ? 1 : Math.max(1, Math.ceil(dist / step));
      for (var n = 0; n < count; n++) {
        var u = count === 1 ? 0 : n / count;
        dense.push({ x: a.x + (z.x - a.x) * u, y: a.y + (z.y - a.y) * u });
      }
    }

    var radius = ((eraser.width || 2) + (stroke.width || 2)) / 2;
    var parts = [], run = [];
    dense.forEach(function (p) {
      if (pointNearStroke(p, eraser, radius)) {
        if (run.length) parts.push(run);
        run = [];
      } else {
        run.push(p);
      }
    });
    if (run.length) parts.push(run);
    return parts.map(function (points) {
      return { tool: 'brush', color: stroke.color, width: stroke.width, points: points };
    });
  }

  function bakeErasers(drawings) {
    var baked = [];
    drawings.forEach(function (stroke) {
      if (stroke.tool !== 'eraser') {
        baked.push(stroke);
        return;
      }
      var next = [];
      baked.forEach(function (brush) {
        eraseBrushStroke(brush, stroke).forEach(function (part) { next.push(part); });
      });
      baked = next;
    });
    return baked;
  }

  function onBrushUp(e) {
    if (!brushState.active) return;
    if (brushState.stroke) {
      if (brushState.stroke.points.length > 0) {
        var b = currentBoard();
        b.drawings.push(brushState.stroke);
        if (brushState.stroke.tool === 'eraser') b.drawings = bakeErasers(b.drawings);
        markDirty();
      }
      brushState.stroke = null;
      drawPaint();
    }
    try { paintCanvas.releasePointerCapture(e.pointerId); } catch (_) {}
  }

  /* ---------------- 套索选择 ---------------- */

  function pointInPoly(x, y, poly) {
    var inside = false;
    for (var i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      var xi = poly[i].x, yi = poly[i].y, xj = poly[j].x, yj = poly[j].y;
      if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) inside = !inside;
    }
    return inside;
  }

  function enterLassoMode() {
    if (brushState.active) exitBrushMode();
    pendingShape = null;
    stage.classList.remove('shape-mode');
    lasso.active = true;
    lasso.drawing = false;
    lasso.moving = false;
    lasso.path = [];
    lasso.els = [];
    lasso.strokes = [];
    paintCanvas.style.pointerEvents = 'auto';
    paintCanvas.classList.add('active', 'lasso');
    canvas.style.pointerEvents = 'none';
    stage.classList.add('lasso-mode');
    $('#lassoBtn').classList.add('primary');
    clearSelection();
    hint.hidden = true;
    syncToolActive();
    updateLassoBar();
    drawPaint();
    toast('拖动画圈选择内容，再拖动即可移动');
  }

  function exitLassoMode() {
    lasso.active = false;
    lasso.drawing = false;
    lasso.moving = false;
    lasso.path = [];
    lasso.els = [];
    lasso.strokes = [];
    lasso.elStart = null;
    lasso.strokeStart = null;
    lasso.pathStart = null;
    paintCanvas.style.pointerEvents = 'none';
    paintCanvas.style.cursor = '';
    paintCanvas.classList.remove('active', 'lasso');
    canvas.style.pointerEvents = '';
    stage.classList.remove('lasso-mode');
    $('#lassoBtn').classList.remove('primary');
    lassoBar.hidden = true;
    applyLassoClasses();
    syncToolActive();
    drawPaint();
  }

  function clearLassoSelection() {
    lasso.els = [];
    lasso.strokes = [];
    lasso.path = [];
    applyLassoClasses();
    updateLassoBar();
    drawPaint();
  }

  /* 同步元素高亮 class，并剔除已失效的引用 */
  function applyLassoClasses() {
    var b = currentBoard();
    if (!lasso.active) {
      $$('.el.lasso-sel', canvas).forEach(function (n) { n.classList.remove('lasso-sel'); });
      return;
    }
    lasso.els = lasso.els.filter(function (id) {
      return b.elements.some(function (e) { return e.id === id; });
    });
    lasso.strokes = lasso.strokes.filter(function (i) { return i >= 0 && i < b.drawings.length; });
    $$('.el', canvas).forEach(function (n) {
      n.classList.toggle('lasso-sel', lasso.els.indexOf(n.dataset.id) >= 0);
    });
  }

  function updateLassoBar() {
    if (!lassoBar) return;
    var n = lasso.els.length + lasso.strokes.length;
    lassoBar.hidden = !(lasso.active && n > 0);
    if (n) lsCount.textContent = '已选 ' + n + ' 项';
  }

  function lassoCompute() {
    var b = currentBoard();
    var poly = lasso.path;
    lasso.els = [];
    lasso.strokes = [];
    if (poly.length < 3) return;

    var minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    poly.forEach(function (p) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    });

    b.elements.forEach(function (el) {
      var pts = [
        [el.x, el.y], [el.x + el.w, el.y], [el.x, el.y + el.h],
        [el.x + el.w, el.y + el.h], [el.x + el.w / 2, el.y + el.h / 2]
      ];
      var hits = 0;
      pts.forEach(function (c) { if (pointInPoly(c[0], c[1], poly)) hits++; });
      var polyInsideEl = el.x < minX && el.x + el.w > maxX && el.y < minY && el.y + el.h > maxY;
      if (hits >= 2 || polyInsideEl) lasso.els.push(el.id);
    });

    b.drawings.forEach(function (s, idx) {
      if (!s.points || !s.points.length) return;
      /* 橡皮痕迹本身不可选中 */
      if (s.tool === 'eraser') return;
      /* 只统计"橡皮没擦掉"的可见点：被擦除的部分不能再被选中 */
      var vis = visiblePoints(b, idx);
      if (!vis.length) return;
      var hits = 0;
      for (var i = 0; i < vis.length; i++) {
        if (pointInPoly(vis[i].x, vis[i].y, poly)) hits++;
      }
      if (hits / vis.length >= 0.5) lasso.strokes.push(idx);
    });
  }

  /* 取一条笔迹的采样点，并标记是否被后续橡皮覆盖 */
  function sampledPoints(b, idx) {
    var s = b.drawings[idx];
    var step = Math.max(1, Math.floor(s.points.length / 40));
    var erasers = [];
    for (var j = idx + 1; j < b.drawings.length; j++) {
      var e2 = b.drawings[j];
      if (e2.tool !== 'eraser' || !e2.points || !e2.points.length) continue;
      var eMinX = Infinity, eMinY = Infinity, eMaxX = -Infinity, eMaxY = -Infinity;
      for (var k = 0; k < e2.points.length; k++) {
        var q = e2.points[k];
        if (q.x < eMinX) eMinX = q.x;
        if (q.x > eMaxX) eMaxX = q.x;
        if (q.y < eMinY) eMinY = q.y;
        if (q.y > eMaxY) eMaxY = q.y;
      }
      var rr = (e2.width || 2) / 2 + 0.5;
      erasers.push({ pts: e2.points, r: rr, x0: eMinX - rr, x1: eMaxX + rr, y0: eMinY - rr, y1: eMaxY + rr });
    }
    var out = [];
    for (var i = 0; i < s.points.length; i += step) {
      var p = s.points[i];
      var vis = true;
      for (var n = 0; n < erasers.length && vis; n++) {
        var er = erasers[n];
        if (p.x < er.x0 || p.x > er.x1 || p.y < er.y0 || p.y > er.y1) continue;
        for (var t = 0; t < er.pts.length; t++) {
          var a = er.pts[t];
          var z = er.pts[Math.min(t + 1, er.pts.length - 1)];
          var vx = z.x - a.x, vy = z.y - a.y;
          var len2 = vx * vx + vy * vy;
          var u = len2 ? ((p.x - a.x) * vx + (p.y - a.y) * vy) / len2 : 0;
          u = Math.max(0, Math.min(1, u));
          var ddx = a.x + vx * u - p.x, ddy = a.y + vy * u - p.y;
          if (ddx * ddx + ddy * ddy <= er.r * er.r) { vis = false; break; }
        }
      }
      out.push({ x: p.x, y: p.y, vis: vis });
    }
    return out;
  }

  function visiblePoints(b, idx) {
    return sampledPoints(b, idx).filter(function (o) { return o.vis; });
  }

  function lassoBounds() {
    var b = currentBoard();
    var minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    lasso.els.forEach(function (id) {
      var el = null;
      for (var i = 0; i < b.elements.length; i++) if (b.elements[i].id === id) { el = b.elements[i]; break; }
      if (!el) return;
      if (el.x < minX) minX = el.x;
      if (el.y < minY) minY = el.y;
      if (el.x + el.w > maxX) maxX = el.x + el.w;
      if (el.y + el.h > maxY) maxY = el.y + el.h;
    });
    lasso.strokes.forEach(function (idx) {
      var s = b.drawings[idx];
      if (!s) return;
      s.points.forEach(function (p) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
      });
    });
    if (minX === Infinity) return null;
    return { x: minX, y: minY, w: maxX - minX, h: maxY - minY };
  }

  function onLassoDown(e) {
    if (!lasso.active) return;
    if (e.button !== 0 && e.button !== 2) return;
    e.preventDefault();
    e.stopPropagation();
    var p = screenToWorld(e.clientX, e.clientY);
    var box = lassoBounds();
    var pad = 8 / currentBoard().view.scale;
    var inside = box && p.x >= box.x - pad && p.x <= box.x + box.w + pad &&
      p.y >= box.y - pad && p.y <= box.y + box.h + pad;

    /* 右键短按打开工具盘；超过阈值后，在选区内移动内容，选区外平移画布 */
    if (e.button === 2) {
      var sx = e.clientX, sy = e.clientY, start = p, moved = false, b0 = currentBoard(), v0 = b0.view, vx = v0.x, vy = v0.y;
      var elStart = lasso.els.map(function (id) { var el = b0.elements.find(function (x) { return x.id === id; }); return el ? { el: el, x: el.x, y: el.y } : null; }).filter(Boolean);
      var strokeStart = lasso.strokes.map(function (idx) { var st = b0.drawings[idx]; return st ? { st: st, pts: st.points.map(function (q) { return { x: q.x, y: q.y }; }) } : null; }).filter(Boolean);
      var pathStart = lasso.path.map(function (q) { return { x: q.x, y: q.y }; });
      function rmove(ev) {
        var dxs = ev.clientX - sx, dys = ev.clientY - sy;
        if (!moved && Math.sqrt(dxs * dxs + dys * dys) > 6) { moved = true; if (inside) pushHistory(); }
        if (!moved) return;
        if (!inside) { v0.x = vx + dxs; v0.y = vy + dys; applyView(); return; }
        var wp = screenToWorld(ev.clientX, ev.clientY), dx = wp.x - start.x, dy = wp.y - start.y;
        elStart.forEach(function (s) { s.el.x = s.x + dx; s.el.y = s.y + dy; syncNode(s.el); });
        strokeStart.forEach(function (s) { s.st.points.forEach(function (q, i) { q.x = s.pts[i].x + dx; q.y = s.pts[i].y + dy; }); });
        lasso.path = pathStart.map(function (q) { return { x: q.x + dx, y: q.y + dy }; }); drawPaint();
      }
      function rup() { window.removeEventListener('pointermove', rmove); window.removeEventListener('pointerup', rup); if (moved) { markDirty(); } else showContextPalette(sx, sy, start); }
      window.addEventListener('pointermove', rmove); window.addEventListener('pointerup', rup); return;
    }

    if (inside) {
      /* 在选中范围内按下（左键或右键）→ 拖动 */
      lasso.moving = true;
      lasso.moveBtn = e.button;
      lasso.moveStart = p;
      pushHistory();
      var b = currentBoard();
      lasso.elStart = lasso.els.map(function (id) {
        for (var i = 0; i < b.elements.length; i++) {
          if (b.elements[i].id === id) return { id: id, x: b.elements[i].x, y: b.elements[i].y };
        }
        return null;
      }).filter(Boolean);
      lasso.strokeStart = lasso.strokes.map(function (idx) {
        var s = b.drawings[idx];
        return s ? { idx: idx, pts: s.points.map(function (q) { return { x: q.x, y: q.y }; }) } : null;
      }).filter(Boolean);
      lasso.pathStart = lasso.path.map(function (q) { return { x: q.x, y: q.y }; });
    } else {
      /* 空白处左键按下 → 重新圈选 */
      lasso.drawing = true;
      lasso.path = [p];
      lasso.els = [];
      lasso.strokes = [];
      applyLassoClasses();
      updateLassoBar();
    }
    try { paintCanvas.setPointerCapture(e.pointerId); } catch (_) {}
    drawPaint();
  }

  function onLassoMove(e) {
    if (!lasso.active) return;
    /* 松键判定：按的是哪个键就检测哪个键的 buttons 位 */
    if (typeof e.buttons === 'number' && (lasso.drawing || lasso.moving)) {
      var bit = 1 << (lasso.moving ? lasso.moveBtn : 0);
      if ((e.buttons & bit) === 0) {
        onLassoUp(e);
        return;
      }
    }
    e.preventDefault();
    e.stopPropagation();
    var p = screenToWorld(e.clientX, e.clientY);

    /* 未操作时只更新光标：落在已选范围内提示可拖动 */
    if (!lasso.moving && !lasso.drawing) {
      var bb = lassoBounds();
      var pd = 8 / currentBoard().view.scale;
      var inSel = bb && p.x >= bb.x - pd && p.x <= bb.x + bb.w + pd &&
        p.y >= bb.y - pd && p.y <= bb.y + bb.h + pd;
      paintCanvas.style.cursor = inSel ? 'move' : 'crosshair';
      return;
    }
    if (lasso.moving) {
      var dx = p.x - lasso.moveStart.x;
      var dy = p.y - lasso.moveStart.y;
      var b = currentBoard();
      lasso.elStart.forEach(function (s) {
        for (var i = 0; i < b.elements.length; i++) {
          if (b.elements[i].id === s.id) {
            b.elements[i].x = s.x + dx;
            b.elements[i].y = s.y + dy;
            syncNode(b.elements[i]);
            break;
          }
        }
      });
      lasso.strokeStart.forEach(function (s) {
        var st = b.drawings[s.idx];
        if (!st) return;
        st.points.forEach(function (q, k) {
          q.x = s.pts[k].x + dx;
          q.y = s.pts[k].y + dy;
        });
      });
      if (lasso.pathStart) {
        lasso.path = lasso.pathStart.map(function (q) { return { x: q.x + dx, y: q.y + dy }; });
      }
      drawPaint();
    } else if (lasso.drawing) {
      var last = lasso.path[lasso.path.length - 1];
      var minDist = 1 / currentBoard().view.scale;
      if (!last || Math.hypot(p.x - last.x, p.y - last.y) >= minDist) {
        lasso.path.push(p);
        drawPaint();
      }
    }
  }

  function onLassoUp(e) {
    if (!lasso.active) return;
    if (lasso.moving) {
      lasso.moving = false;
      lasso.elStart = null;
      lasso.strokeStart = null;
      lasso.pathStart = null;
      markDirty();
      updateLassoBar();
      drawPaint();
    } else if (lasso.drawing) {
      lasso.drawing = false;
      lassoCompute();
      applyLassoClasses();
      updateLassoBar();
      drawPaint();
      var n = lasso.els.length + lasso.strokes.length;
      if (n) toast('已选中 ' + n + ' 项，可直接拖动或复制/删除');
    }
    try { paintCanvas.releasePointerCapture(e.pointerId); } catch (_) {}
  }

  function lassoDelete() {
    var n = lasso.els.length + lasso.strokes.length;
    if (!n) return;
    pushHistory();
    var b = currentBoard();
    lasso.strokes.slice().sort(function (a, c) { return c - a; }).forEach(function (idx) {
      b.drawings.splice(idx, 1);
    });
    for (var i = b.elements.length - 1; i >= 0; i--) {
      if (lasso.els.indexOf(b.elements[i].id) >= 0) b.elements.splice(i, 1);
    }
    lasso.els = [];
    lasso.strokes = [];
    lasso.path = [];
    applyLassoClasses();
    renderCanvas();
    renderSidebar();
    markDirty();
    updateLassoBar();
    drawPaint();
    toast('已删除 ' + n + ' 项');
  }

  function lassoDuplicate() {
    var n = lasso.els.length + lasso.strokes.length;
    if (!n) return;
    pushHistory();
    var b = currentBoard();
    var off = 26;
    var newIds = [];
    lasso.els.forEach(function (id) {
      for (var i = 0; i < b.elements.length; i++) {
        if (b.elements[i].id !== id) continue;
        var copy = JSON.parse(JSON.stringify(b.elements[i]));
        copy.id = uid();
        copy.x += off;
        copy.y += off;
        b.elements.push(copy);
        newIds.push(copy.id);
        break;
      }
    });
    var newStrokes = [];
    lasso.strokes.forEach(function (idx) {
      var s = b.drawings[idx];
      if (!s) return;
      var copy = JSON.parse(JSON.stringify(s));
      copy.points.forEach(function (q) { q.x += off; q.y += off; });
      b.drawings.push(copy);
      newStrokes.push(b.drawings.length - 1);
    });
    lasso.els = newIds;
    lasso.strokes = newStrokes;
    lasso.path = [];
    applyLassoClasses();
    renderCanvas();
    renderSidebar();
    markDirty();
    updateLassoBar();
    drawPaint();
    toast('已复制 ' + n + ' 项');
  }

  /* 套索覆盖层（在 drawPaint 里调用，世界坐标） */
  function drawLassoOverlay() {
    if (!paintCtx) return;
    var b = currentBoard();
    var sc = b.view.scale || 1;

    if (lasso.strokes.length) {
      paintCtx.save();
      paintCtx.globalCompositeOperation = 'source-over';
      lasso.strokes.forEach(function (idx) {
        var s = b.drawings[idx];
        if (!s || !s.points.length) return;
        var pts = sampledPoints(b, idx);
        paintCtx.strokeStyle = 'rgba(59,91,219,.45)';
        paintCtx.lineWidth = (s.width || 2) + 7 / sc;
        paintCtx.lineCap = 'round';
        paintCtx.lineJoin = 'round';
        paintCtx.beginPath();
        var on = false;
        for (var i = 0; i < pts.length; i++) {
          if (pts[i].vis) {
            if (!on) { paintCtx.moveTo(pts[i].x, pts[i].y); on = true; }
            else paintCtx.lineTo(pts[i].x, pts[i].y);
          } else {
            on = false;
          }
        }
        paintCtx.stroke();
      });
      paintCtx.restore();
    }

    if (lasso.path.length > 1) {
      paintCtx.save();
      paintCtx.beginPath();
      paintCtx.moveTo(lasso.path[0].x, lasso.path[0].y);
      for (var i = 1; i < lasso.path.length; i++) paintCtx.lineTo(lasso.path[i].x, lasso.path[i].y);
      if (!lasso.drawing) {
        paintCtx.closePath();
        paintCtx.fillStyle = 'rgba(59,91,219,.07)';
        paintCtx.fill();
      }
      paintCtx.setLineDash([6 / sc, 4 / sc]);
      paintCtx.lineWidth = 1.5 / sc;
      paintCtx.strokeStyle = 'rgba(59,91,219,.9)';
      paintCtx.stroke();
      paintCtx.restore();
    }
  }


  function assetDb() {
    if (assetDbPromise) return assetDbPromise;
    assetDbPromise = new Promise(function (resolve, reject) {
      var req = indexedDB.open('panel-assets-v1', 1);
      req.onupgradeneeded = function () { var db = req.result; if (!db.objectStoreNames.contains('assets')) db.createObjectStore('assets', { keyPath: 'id' }); if (!db.objectStoreNames.contains('folders')) db.createObjectStore('folders', { keyPath: 'id' }); };
      req.onsuccess = function () { resolve(req.result); }; req.onerror = function () { reject(req.error); };
    });
    return assetDbPromise;
  }
  function assetTx(store, mode, action) { return assetDb().then(function (db) { return new Promise(function (resolve, reject) { var tx = db.transaction(store, mode), req = action(tx.objectStore(store)); req.onsuccess = function () { resolve(req.result); }; req.onerror = function () { reject(req.error); }; }); }); }
  function loadAssetUrl(id, callback) {
    if (assetUrls[id]) { callback(assetUrls[id]); return; }
    if (!assetUrlPending[id]) {
      assetUrlPending[id] = assetTx('assets', 'readonly', function (s) { return s.get(id); }).then(function (a) {
        if (a) return (assetUrls[id] = URL.createObjectURL(a.blob));
      }).catch(function () {}).finally(function () { delete assetUrlPending[id]; });
    }
    assetUrlPending[id].then(function (url) { if (url) callback(url); });
  }
  function nodeById(id) {
    return canvas.querySelector('.el[data-id="' + id + '"]');
  }

  function buildEl(el) {
    var node = document.createElement('div');
    node.className = 'el el-' + el.type;
    if (el.type === 'text' && el.bordered) node.classList.add('boxed');
    node.dataset.id = el.id;
    node.style.left = el.x + 'px';
    node.style.top = el.y + 'px';
    node.style.width = el.w + 'px';
    node.style.height = el.h + 'px';

    var inner = document.createElement('div');
    inner.className = 'el-inner';

    if (el.type === 'shape') {
      var svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      svg.setAttribute('viewBox', '0 0 ' + el.w + ' ' + el.h);
      svg.setAttribute('preserveAspectRatio', 'none');
      var shapeNode = el.shape === 'ellipse' ? document.createElementNS('http://www.w3.org/2000/svg', 'ellipse') :
        el.shape === 'line' || el.shape === 'arrow' ? document.createElementNS('http://www.w3.org/2000/svg', 'line') : document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      var inset = el.lineWidth / 2;
      if (el.shape === 'ellipse') { shapeNode.setAttribute('cx', el.w / 2); shapeNode.setAttribute('cy', el.h / 2); shapeNode.setAttribute('rx', Math.max(0, el.w / 2 - inset)); shapeNode.setAttribute('ry', Math.max(0, el.h / 2 - inset)); }
      else if (el.shape === 'line' || el.shape === 'arrow') { shapeNode.setAttribute('x1', el.directionX < 0 ? el.w - inset : inset); shapeNode.setAttribute('y1', el.directionY < 0 ? el.h - inset : inset); shapeNode.setAttribute('x2', el.directionX < 0 ? inset : el.w - inset); shapeNode.setAttribute('y2', el.directionY < 0 ? inset : el.h - inset); }
      else { shapeNode.setAttribute('x', inset); shapeNode.setAttribute('y', inset); shapeNode.setAttribute('width', Math.max(0, el.w - el.lineWidth)); shapeNode.setAttribute('height', Math.max(0, el.h - el.lineWidth)); }
      shapeNode.setAttribute('fill', el.shape === 'line' || el.shape === 'arrow' ? 'none' : el.fill);
      shapeNode.setAttribute('stroke', el.stroke); shapeNode.setAttribute('stroke-width', el.lineWidth);
      if (el.shape === 'arrow') {
        var marker = document.createElementNS('http://www.w3.org/2000/svg', 'marker');
        marker.setAttribute('id', 'arrow-' + el.id); marker.setAttribute('markerWidth', '8'); marker.setAttribute('markerHeight', '8'); marker.setAttribute('refX', '6'); marker.setAttribute('refY', '3'); marker.setAttribute('orient', 'auto'); marker.setAttribute('markerUnits', 'strokeWidth');
        var tip = document.createElementNS('http://www.w3.org/2000/svg', 'path'); tip.setAttribute('d', 'M0,0 L0,6 L7,3 z'); tip.setAttribute('fill', el.stroke); marker.appendChild(tip);
        var defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs'); defs.appendChild(marker); svg.appendChild(defs); shapeNode.setAttribute('marker-end', 'url(#arrow-' + el.id + ')');
      }
      svg.appendChild(shapeNode);
      /* 透明描边副本：只有边框附近可选中，宽度随缩放换算保证屏幕手感一致 */
      var hit = shapeNode.cloneNode(false);
      hit.setAttribute('class', 'shape-hit');
      hit.setAttribute('fill', 'none');
      hit.setAttribute('stroke', 'transparent');
      hit.setAttribute('stroke-linecap', 'round');
      hit.removeAttribute('marker-end');
      hit.setAttribute('stroke-width', String(14 / (currentBoard().view.scale || 1)));
      svg.appendChild(hit);
      inner.appendChild(svg);
    } else if (el.type === 'image') {
      var img = document.createElement('img');
      img.src = el.src || '';
      if (el.assetId) loadAssetUrl(el.assetId, function (url) { img.src = url; });
      img.alt = '';
      img.draggable = false;
      inner.appendChild(img);
    } else if (el.type === 'anchorlink') {
      /* 跳转按钮：点一下跳到它指向的锚点（可以跨画板/跨页） */
      var linkBody = document.createElement('div');
      linkBody.className = 'body';
      linkBody.textContent = el.text || '跳转';
      linkBody.style.fontSize = el.fontSize + 'px';
      linkBody.style.color = '#2b6cb0';
      linkBody.style.fontWeight = '600';
      inner.appendChild(linkBody);
    } else {
      var body = document.createElement('div');
      body.className = 'body';
      body.textContent = el.text;
      paintBodyLinks(body, el.text);
      body.spellcheck = false;
      /* plaintext-only：粘贴只取纯文本，避免网址被粘成链接标题 */
      body.setAttribute('contenteditable', 'plaintext-only');
      body.style.fontSize = el.fontSize + 'px';
      body.style.fontWeight = el.bold ? '700' : '400';
      body.style.fontStyle = el.italic ? 'italic' : 'normal';
      body.style.textAlign = el.align || 'left';

      if (el.type === 'text') {
        body.style.color = el.color;
      } else if (el.type === 'sticky') {
        inner.style.background = el.color;
        body.style.color = '#3d3620';
      } else if (el.type === 'tag') {
        inner.style.background = el.color;
        body.style.color = '#2b3550';
      }

      inner.appendChild(body);

      body.addEventListener('input', function () {
        el.text = body.innerText.replace(/\u00a0/g, ' ');
        markDirty();
      });

      body.addEventListener('focus', function () {
        if (editingId !== el.id) {
          pushHistory();
          editingId = el.id;
        }
        node.dataset.editing = 'true';
        select(el.id); renderSelbar(); renderFloatingTextBar(); positionTextBar(node);
      });

      body.addEventListener('blur', function () {
        node.dataset.editing = 'false';
        if (editingId === el.id) editingId = null;
        renderSelbar(); renderFloatingTextBar();
        el.text = body.innerText.replace(/\u00a0/g, ' ');
        if (!el.text.trim()) {
          if (el.type === 'text') {
            setTimeout(function () {
              if (!el.text.trim()) removeElement(el.id, false);
            }, 0);
          }
          return;
        }
        markDirty();
        paintBodyLinks(body, el.text);
      });

      body.addEventListener('keydown', function (e) {
        if (e.key === 'Escape') {
          e.preventDefault();
          body.blur();
        }
      });
    }

    var handle = document.createElement('div');
    handle.className = 'handle';
    handle.title = '拖动调整大小';

    node.appendChild(inner);
    node.appendChild(handle);

    node.addEventListener('pointerdown', function (e) {
      onElementPointerDown(e, el, node, handle);
    });

    return node;
  }

  function syncNode(el) {
    var n = nodeById(el.id);
    if (!n) return;
    n.style.left = el.x + 'px';
    n.style.top = el.y + 'px';
    n.style.width = el.w + 'px';
    n.style.height = el.h + 'px';
    if (el.type === 'text') n.classList.toggle('boxed', !!el.bordered);
    var inner = n.querySelector('.el-inner');
    var body = n.querySelector('.body');
    if (el.type === 'sticky' || el.type === 'tag') inner.style.background = el.color;
    if (body) {
      body.style.fontSize = el.fontSize + 'px';
      body.style.fontWeight = el.bold ? '700' : '400';
      body.style.fontStyle = el.italic ? 'italic' : 'normal';
      body.style.textAlign = el.align || 'left';
      if (el.type === 'text') body.style.color = el.color;
      if (el.type === 'anchorlink') {
        body.style.color = '#2b6cb0';
        if (body.textContent !== (el.text || '')) body.textContent = el.text || '';
      }
    }
    if (el.type === 'shape') {
      var shape = n.querySelector('svg > rect, svg > ellipse, svg > line');
      if (shape) {
        var svg = n.querySelector('svg'), inset = el.lineWidth / 2;
        if (svg) svg.setAttribute('viewBox', '0 0 ' + el.w + ' ' + el.h);
        shape.setAttribute('stroke', el.stroke); shape.setAttribute('stroke-width', el.lineWidth); shape.setAttribute('fill', el.shape === 'line' || el.shape === 'arrow' ? 'none' : el.fill);
        if (el.shape === 'ellipse') { shape.setAttribute('cx', el.w / 2); shape.setAttribute('cy', el.h / 2); shape.setAttribute('rx', Math.max(0, el.w / 2 - inset)); shape.setAttribute('ry', Math.max(0, el.h / 2 - inset)); }
        else if (el.shape === 'line' || el.shape === 'arrow') { shape.setAttribute('x1', el.directionX < 0 ? el.w - inset : inset); shape.setAttribute('y1', el.directionY < 0 ? el.h - inset : inset); shape.setAttribute('x2', el.directionX < 0 ? inset : el.w - inset); shape.setAttribute('y2', el.directionY < 0 ? inset : el.h - inset); }
        else { shape.setAttribute('x', inset); shape.setAttribute('y', inset); shape.setAttribute('width', Math.max(0, el.w - el.lineWidth)); shape.setAttribute('height', Math.max(0, el.h - el.lineWidth)); }
      }
      var tip = n.querySelector('marker path'); if (tip) tip.setAttribute('fill', el.stroke);
      var hit = n.querySelector('svg > .shape-hit');
      if (hit && shape) {
        Array.prototype.forEach.call(shape.attributes, function (a) {
          if (a.name === 'class' || a.name === 'marker-end') return;
          hit.setAttribute(a.name, a.value);
        });
        hit.setAttribute('class', 'shape-hit');
        hit.setAttribute('fill', 'none');
        hit.setAttribute('stroke', 'transparent');
        hit.setAttribute('stroke-width', String(14 / (currentBoard().view.scale || 1)));
      }
    }
  }

  /* ------------------------------ selection ------------------------------ */

  function select(id) {
    if (selection === id) return;
    selection = id;
    $$('.el', canvas).forEach(function (n) {
      n.classList.toggle('sel', n.dataset.id === id);
    });
    renderSelbar();
  }

  function clearSelection() {
    selection = null;
    $$('.el.sel', canvas).forEach(function (n) { n.classList.remove('sel'); });
    renderSelbar();
  }

  function selectedEl() {
    if (!selection) return null;
    var list = currentBoard().elements;
    for (var i = 0; i < list.length; i++) if (list[i].id === selection) return list[i];
    return null;
  }

  function positionTextBar(node) {
    if (!node || !editingId || !floatingTextBar) return;
    var r = node.getBoundingClientRect();
    floatingTextBar.style.left = Math.max(12, Math.min(window.innerWidth - floatingTextBar.offsetWidth - 12, r.left + r.width / 2 - floatingTextBar.offsetWidth / 2)) + 'px';
    floatingTextBar.style.top = Math.max(8, r.top - floatingTextBar.offsetHeight - 8) + 'px';
  }
  function textFormatHtml(el) {
    return '<div class="sb-group"><span class="sb-label">字号</span><button data-sb="minus">−</button><span class="sb-val">' + el.fontSize + '</span><button data-sb="plus">＋</button></div><div class="sb-sep"></div><div class="sb-group"><button data-style="bold" class="' + (el.bold ? 'active' : '') + '" title="粗体"><b>B</b></button><button data-style="italic" class="' + (el.italic ? 'active' : '') + '" title="斜体"><i>I</i></button><button data-style="boxed" class="' + (el.bordered ? 'active' : '') + '" title="加黑色边框">▭</button><button data-style="align" data-value="left" title="左对齐">≡</button><button data-style="align" data-value="center" title="居中">≡</button><button data-style="align" data-value="right" title="右对齐">≡</button></div><div class="sb-sep"></div><div class="sb-group"><input type="color" data-text-color value="' + el.color + '" title="文字颜色"></div>';
  }
  function renderFloatingTextBar() {
    if (!floatingTextBar) return;
    var el = selectedEl();
    if (!editingId || !el || el.type !== 'text') { floatingTextBar.hidden = true; return; }
    floatingTextBar.innerHTML = textFormatHtml(el); floatingTextBar.hidden = false;
    requestAnimationFrame(function () { positionTextBar(nodeById(editingId)); });
  }
  function applyTextFormatControl(target) {
    var el = selectedEl(); if (!el || el.type !== 'text') return;
    pushHistory();
    if (target.dataset.sb === 'minus' || target.dataset.sb === 'plus') el.fontSize = clamp(el.fontSize + (target.dataset.sb === 'plus' ? 2 : -2), 10, 96);
    else if (target.dataset.style === 'bold') el.bold = !el.bold;
    else if (target.dataset.style === 'italic') el.italic = !el.italic;
    else if (target.dataset.style === 'boxed') el.bordered = !el.bordered;
    else if (target.dataset.style === 'align') el.align = target.dataset.value;
    else if (target.dataset.textColor) { el.color = target.value; rememberTextColor(target.value); }
    else return;
    pushHistory(); syncNode(el); markDirty(); renderSelbar(); renderFloatingTextBar();
  }
  if (floatingTextBar) {
    floatingTextBar.addEventListener('pointerdown', function (e) { if (e.target.closest('button,input')) e.preventDefault(); });
    floatingTextBar.addEventListener('click', function (e) { var t = e.target.closest('button'); if (t) applyTextFormatControl(t); });
    floatingTextBar.addEventListener('input', function (e) { if (e.target.matches('[data-text-color]')) applyTextFormatControl(e.target); });
  }
  function renderSelbar() {
    var el = selectedEl();
    if (!el) {
      selbar.classList.remove('show');
      return;
    }
    var html = '';
    if (el.type === 'shape') {
      html += '<div class="sb-group"><span class="sb-label">描边</span><input type="color" data-style="stroke" value="' + el.stroke + '"><span class="sb-label">填充</span><input type="color" data-style="fill" value="' + (el.fill === 'transparent' ? '#ffffff' : el.fill) + '"><label class="sb-label">线宽</label><input type="range" data-style="lineWidth" min="1" max="12" value="' + el.lineWidth + '"></div><div class="sb-sep"></div>';
    }
    if (el.type === 'text') html += '<div class="sb-group"><button data-style="bold" class="' + (el.bold ? 'active' : '') + '" title="粗体"><b>B</b></button><button data-style="italic" class="' + (el.italic ? 'active' : '') + '" title="斜体"><i>I</i></button><button data-style="align" data-value="left" title="左对齐">≡</button><button data-style="align" data-value="center" title="居中">≡</button><button data-style="align" data-value="right" title="右对齐">≡</button></div><div class="sb-sep"></div><div class="sb-group"><input type="color" data-text-color value="' + el.color + '" title="文字颜色"></div><div class="sb-sep"></div>';
    if (el.type !== 'image' && el.type !== 'shape') {
      html += '<div class="sb-group"><span class="sb-label">字号</span>'+
        '<button data-sb="minus" title="减小字号">−</button>' +
        '<span class="sb-val">' + el.fontSize + '</span>' +
        '<button data-sb="plus" title="增大字号">＋</button></div>' +
        '<div class="sb-sep"></div>';

      if (el.type !== 'anchorlink') {
        var colors = el.type === 'text' ? TEXT_COLORS : STICKY_COLORS;
        html += '<div class="sb-group">';
        colors.forEach(function (c) {
          html += '<button class="swatch' + (c === el.color ? ' active' : '') + '" data-color="' + c +
            '" style="background:' + c + '" title="颜色"></button>';
        });
        html += '</div><div class="sb-sep"></div>';
      }
      if (el.type === 'anchorlink') {
        html += '<div class="sb-group"><button data-sb="retarget" title="重新选择跳转目标">改目标</button></div><div class="sb-sep"></div>';
      }
    }
    html += '<button data-sb="dup" title="复制">复制</button>' +
      '<button data-sb="del" class="danger" title="删除">删除</button>';
    selbar.innerHTML = html;
    selbar.classList.add('show');
    if (editingId) requestAnimationFrame(function () { positionTextBar(nodeById(editingId)); });
  }

  /* 只拦截按钮的默认行为：颜色/线宽用的 input 需要正常获得焦点才能弹出取色器 */
  selbar.addEventListener('pointerdown', function (e) { if (e.target.closest('button')) e.preventDefault(); });
  selbar.addEventListener('input', function (e) {
    var el = selectedEl(); if (!el) return;
    if (e.target.matches('[data-text-color]')) { el.color = e.target.value; rememberTextColor(e.target.value); }
    else if (e.target.dataset.style === 'stroke' || e.target.dataset.style === 'fill') el[e.target.dataset.style] = e.target.value;
    else if (e.target.dataset.style === 'lineWidth') el.lineWidth = Number(e.target.value) || 2;
    else return;
    syncNode(el); markDirty(); renderFloatingTextBar();
  });
  selbar.addEventListener('click', function (e) {
    /* 取色器和线宽滑块由 input 事件处理；点击后重建工具条会把正在取色的 input 销毁 */
    var btn = e.target.closest('button[data-sb], button[data-color], button[data-style]');
    if (!btn) return;
    var el = selectedEl();
    if (!el) return;

    if (btn.dataset.style) {
      pushHistory();
      if (btn.dataset.style === 'bold') el.bold = !el.bold;
      else if (btn.dataset.style === 'italic') el.italic = !el.italic;
      else if (btn.dataset.style === 'align') el.align = btn.dataset.value;
      syncNode(el); markDirty(); renderSelbar(); renderFloatingTextBar(); return;
    }
    if (btn.dataset.color) {
      pushHistory();
      el.color = btn.dataset.color;
      if (el.type === 'text') rememberTextColor(el.color);
      syncNode(el);
      markDirty();
      renderSelbar(); renderFloatingTextBar();
      return;
    }

    var act = btn.dataset.sb;
    if (act === 'minus' || act === 'plus') {
      pushHistory();
      el.fontSize = clamp(el.fontSize + (act === 'plus' ? 2 : -2), 10, 96);
      syncNode(el);
      markDirty();
      renderSelbar(); renderFloatingTextBar();
    } else if (act === 'dup') {
      duplicateSelected();
    } else if (act === 'retarget') {
      openJumpPicker();
    } else if (act === 'del') {
      removeSelected();
    }
  });

  /* ------------------------------ element ops ------------------------------ */

  /* 复制 / 粘贴（Ctrl+C / Ctrl+V）：内部剪贴板保存一份元素副本，粘贴时错开一点位置 */
  var elClipboard = null;
  function typeLabel(el) {
    return el.type === 'image' ? '图片' : el.type === 'sticky' ? '便签' : el.type === 'tag' ? '标签' : el.type === 'shape' ? '图形' : '文字';
  }
  function copySelected() {
    var el = selectedEl();
    if (!el) return false;
    elClipboard = JSON.parse(JSON.stringify(el));
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(JSON.stringify({ panelElement: el })).catch(function () { /* ignore */ });
      }
    } catch (e) { /* ignore */ }
    toast('已复制' + typeLabel(el));
    return true;
  }
  function pasteElement(data) {
    var src = data || elClipboard;
    if (!src) return false;
    var target = captureImageTarget();
    var el = JSON.parse(JSON.stringify(src));
    el.id = uid();
    el.x = (Number(el.x) || 0) + 24;
    el.y = (Number(el.y) || 0) + 24;
    queueImageInsert(function () {
      if (!commitImages(target, [el])) return;
      if (target.board === currentBoard() && target.elements === target.board.elements) select(el.id);
      toast('已粘贴' + typeLabel(el));
    });
    return true;
  }

  /* 把剪贴板里的外部文字粘成一个文字元素 */
  function pastePlainText(text) {
    var t = String(text || '');
    if (!t.trim()) return false;
    pushHistory();
    var scale = currentBoard().view.scale || 1;
    var c = centerOfViewport();
    var w = Math.round(520 / scale);
    var h = Math.round(90 / scale);
    var el = {
      id: uid(),
      type: 'text',
      x: Math.round(c.x - w / 2),
      y: Math.round(c.y - h / 2),
      w: w,
      h: h,
      text: t,
      fontSize: Math.max(6, Math.round(18 / scale)),
      color: lastTextColor
    };
    currentBoard().elements.push(el);
    renderCanvas();
    select(el.id);
    markDirty();
    toast('已粘贴文字');
    return true;
  }

  function duplicateSelected() {
    var el = selectedEl();
    if (!el) return;
    pushHistory();
    var copy = JSON.parse(JSON.stringify(el));
    copy.id = uid();
    copy.x += 26;
    copy.y += 26;
    currentBoard().elements.push(copy);
    renderCanvas();
    select(copy.id);
    markDirty();
  }

  function removeSelected() {
    if (!selection) return;
    removeElement(selection, true);
  }

  function removeElement(id, fromUser) {
    var b = currentBoard();
    var i = b.elements.findIndex(function (e) { return e.id === id; });
    if (i < 0) return;
    if (fromUser !== false) pushHistory();
    b.elements.splice(i, 1);
    if (selection === id) selection = null;
    renderCanvas();
    markDirty();
  }

  function focusEl(id, selectAll) {
    var node = nodeById(id);
    if (!node) return;
    var body = node.querySelector('.body');
    if (!body) return;
    body.focus();
    var r = document.createRange();
    r.selectNodeContents(body);
    if (!selectAll) r.collapse(false);
    var sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(r);
  }

  function centerOfViewport() {
    var r = stage.getBoundingClientRect();
    return screenToWorld(r.left + r.width / 2, r.top + r.height / 2);
  }

  function addText(x, y) {
    pushHistory();
    /* 新文字框按当前缩放反向换算，保证屏幕上看起来大小一致 */
    var scale = (currentBoard().view && currentBoard().view.scale) || 1;
    var el = {
      id: uid(), type: 'text',
      x: Math.round(x), y: Math.round(y),
      w: Math.max(80, Math.round(320 / scale)),
      h: Math.max(24, Math.round(86 / scale)),
      text: '', fontSize: Math.max(6, Math.round(20 / scale)), color: lastTextColor
    };
    currentBoard().elements.push(el);
    renderCanvas();
    select(el.id);
    focusEl(el.id, false);
    markDirty();
  }

  /* 图片插入尺寸：按当前缩放反向换算，保证屏幕上看起来大小一致 */
  function imageDisplaySize(nativeW, nativeH, scale) {
    var maxW = 460 / scale, maxH = 620 / scale;
    var w = Math.min(maxW, nativeW / scale);
    var h = w * (nativeH / nativeW);
    if (h > maxH) {
      h = maxH;
      w = h * (nativeW / nativeH);
    }
    return { w: Math.round(w), h: Math.round(h) };
  }

  function addSticky() {
    var c = centerOfViewport();
    pushHistory();
    var el = {
      id: uid(), type: 'sticky',
      x: Math.round(c.x - 130), y: Math.round(c.y - 100),
      w: 260, h: 200, text: '', fontSize: 15,
      color: STICKY_COLORS[0]
    };
    currentBoard().elements.push(el);
    renderCanvas();
    select(el.id);
    focusEl(el.id, false);
    markDirty();
  }

  function addTag() {
    var c = centerOfViewport();
    pushHistory();
    var el = {
      id: uid(), type: 'tag',
      x: Math.round(c.x - 70), y: Math.round(c.y - 20),
      w: 148, h: 42, text: '新标签', fontSize: 14,
      color: '#dfeaff'
    };
    currentBoard().elements.push(el);
    renderCanvas();
    select(el.id);
    markDirty();
  }

  var shapeNames = { rect: '矩形', ellipse: '圆形', line: '直线', arrow: '箭头' };
  var pendingShape = null;
  function cancelShape() {
    pendingShape = null;
    pendingShapePoint = null;
    stage.classList.remove('shape-mode');
    syncToolActive();
  }
  function beginShape(kind, point) {
    /* 再点一次同一个图形 = 取消 */
    if (pendingShape === kind) { cancelShape(); return; }
    /* 图形与画笔/套索互斥，避免互相抢指针事件 */
    if (brushState.active) exitBrushMode();
    if (lasso.active) exitLassoMode();
    pendingShape = kind;
    if (point) pendingShapePoint = point;
    stage.classList.add('shape-mode');
    syncToolActive();
    toast('在画布上拖动绘制' + (shapeNames[kind] || '图形') + '，画完自动退出');
  }
  var pendingShapePoint = null;
  function startShapeDraw(e) {
    var start = pendingShapePoint || screenToWorld(e.clientX, e.clientY), kind = pendingShape;
    pendingShapePoint = null;
    pushHistory();
    /* 线宽同样按当前缩放反向换算：设定值按屏幕像素看，缩放下粗细观感一致 */
    var viewScale = (currentBoard().view && currentBoard().view.scale) || 1;
    var lineWorld = Math.round((shapeStyle.lineWidth / viewScale) * 10) / 10;
    var el = { id: uid(), type: 'shape', shape: kind, x: start.x, y: start.y, w: 2, h: 2, text: '', fontSize: 16, color: '#1c2130', stroke: shapeStyle.stroke, fill: shapeStyle.fill, lineWidth: Math.max(0.5, lineWorld), directionX: 1, directionY: 1 };
    currentBoard().elements.push(el); renderCanvas(); select(el.id);
    var moved = false;
    function move(ev) {
      var p = screenToWorld(ev.clientX, ev.clientY);
      if (Math.abs(p.x - start.x) > 2 || Math.abs(p.y - start.y) > 2) moved = true;
      el.x = Math.min(start.x, p.x); el.y = Math.min(start.y, p.y); el.w = Math.max(2, Math.abs(p.x - start.x)); el.h = Math.max(2, Math.abs(p.y - start.y));
      el.directionX = p.x >= start.x ? 1 : -1; el.directionY = p.y >= start.y ? 1 : -1; syncNode(el);
    }
    /* 画完一个图形就退出图形工具：习惯性再点一下画布不会又画出第二个；
       只点了一下没拖动就当作取消，丢弃这个空图形 */
    function up() {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      if (!moved) {
        var list = currentBoard().elements, i = list.indexOf(el);
        if (i >= 0) list.splice(i, 1);
        selection = null;
        renderCanvas();
      } else {
        markDirty();
      }
      cancelShape();
      renderSelbar();
    }
    window.addEventListener('pointermove', move); window.addEventListener('pointerup', up);
  }

  /* ------------------------------ images ------------------------------ */

  function renderAssets() {
    if (!assetDrawer.classList.contains('open')) return;
    Promise.all([assetTx('assets', 'readonly', function (s) { return s.getAll(); }), assetTx('folders', 'readonly', function (s) { return s.getAll(); })]).then(function (r) {
      if (!assetDrawer.classList.contains('open')) return;
      var assets = r[0] || [], folders = r[1] || [], chosen = assetFolder.value;
      assetFolder.innerHTML = '<option value="">全部素材</option>' + folders.map(function (f) { return '<option value="' + f.id + '">' + esc(f.name) + '</option>'; }).join(''); assetFolder.value = chosen;
      assets = assets.filter(function (a) { return !chosen || a.folderId === chosen; }); assetList.innerHTML = '';
      assets.forEach(function (a) { var item = document.createElement('div'); item.className = 'asset-item'; var img = document.createElement('img'); loadAssetUrl(a.id, function (u) { img.src = u; }); item.appendChild(img); item.insertAdjacentHTML('beforeend', '<div class="asset-item-name">' + esc(a.name) + '</div><div class="asset-item-actions"><button data-insert="' + a.id + '">插入</button><button class="danger" data-delete="' + a.id + '">删除</button></div>'); assetList.appendChild(item); });
    });
  }
  function saveAssets(files, folderId) {
    var list = Array.prototype.slice.call(files || []).filter(function (f) { return f.type.indexOf('image/') === 0; });
    Promise.all(list.map(function (f) { var a = { id: uid(), name: f.name || ('截图-' + dateStr()), type: f.type, folderId: folderId || null, createdAt: now(), blob: f }; return assetTx('assets', 'readwrite', function (s) { return s.put(a); }); })).then(function () { renderAssets(); toast('已保存到截图库'); });
  }
  function insertAsset(id, point) {
    var target = captureImageTarget();
    var p = point || centerOfViewport();
    return queueImageInsert(async function () {
      var a = await assetTx('assets', 'readonly', function (s) { return s.get(id); });
      if (!a) return;
      var url = URL.createObjectURL(a.blob);
      try {
        var img = await loadImage(url);
        var s = imageDisplaySize(img.width, img.height, target.scale);
        commitImages(target, [{ id: uid(), type: 'image', assetId: id, src: '', x: p.x - s.w / 2, y: p.y - s.h / 2, w: s.w, h: s.h, text: '', fontSize: 16, color: '#1c2130' }]);
      } finally {
        URL.revokeObjectURL(url);
      }
    });
  }
  function readFile(file) {
    return new Promise(function (resolve, reject) {
      var reader = new FileReader();
      reader.onload = function () { resolve(reader.result); };
      reader.onerror = reject;
      reader.readAsDataURL(file);
    });
  }

  function loadImage(src) {
    return new Promise(function (resolve, reject) {
      var img = new Image();
      img.onload = function () { resolve(img); };
      img.onerror = reject;
      img.src = src;
    });
  }

  async function compressImage(file) {
    var url = URL.createObjectURL(file);
    try {
      var img = await loadImage(url);
      var scale = Math.min(1, 1600 / Math.max(img.width, img.height));
      if (scale === 1 && file.size < 280000) {
        return { src: await readFile(file), w: img.width, h: img.height };
      }
      var w = Math.max(1, Math.round(img.width * scale));
      var h = Math.max(1, Math.round(img.height * scale));
      var c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      try {
        c.getContext('2d').drawImage(img, 0, 0, w, h);
        return { src: c.toDataURL('image/webp', 0.9), w: w, h: h };
      } finally {
        c.width = c.height = 0;
      }
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  var imageInsertQueue = Promise.resolve();
  function queueImageInsert(work) {
    // 粘贴按发起顺序提交，且不同时解码多张原图。
    imageInsertQueue = imageInsertQueue.then(work).catch(function () {
      toast('图片插入失败，请重试');
    });
    return imageInsertQueue;
  }

  function captureImageTarget() {
    var board = currentBoard();
    return { board: board, elements: board.elements, scale: (board.view && board.view.scale) || 1 };
  }

  function commitImages(target, elements) {
    var b = target.board;
    if (state.boards.indexOf(b) < 0 || (b.pages ? !b.pages.some(function (p) {
      return p.elements === target.elements;
    }) : b.elements !== target.elements)) {
      toast('原画板或页面已变化，本次插入已取消');
      return false;
    }
    pushHistory();
    elements.forEach(function (el) { target.elements.push(el); });
    if (b === currentBoard() && b.elements === target.elements) renderCanvas();
    markDirty(b);
    return true;
  }

  function addImages(files, point) {
    var list = Array.prototype.slice.call(files || []).filter(function (f) {
      return f && f.type && f.type.indexOf('image/') === 0;
    });
    if (!list.length) return;

    var c = point || centerOfViewport();
    var target = captureImageTarget();
    return queueImageInsert(async function () {
      var elements = [];
      for (var i = 0; i < list.length; i++) {
        var r = await compressImage(list[i]).catch(function () { return null; });
        if (!r) continue;
        var s = imageDisplaySize(r.w, r.h, target.scale);
        var offset = elements.length * 28;
        elements.push({
          id: uid(), type: 'image',
          x: Math.round(c.x - s.w / 2 + offset),
          y: Math.round(c.y - s.h / 2 + offset),
          w: s.w, h: s.h,
          text: '', fontSize: 16, color: '#1c2130', src: r.src
        });
      }
      if (!elements.length) { toast('图片读取失败，请换一张试试'); return; }
      if (commitImages(target, elements)) toast('已插入 ' + elements.length + ' 张图片');
    });
  }

  /* ------------------------------ interaction ------------------------------ */

  function screenToWorld(clientX, clientY) {
    var r = stage.getBoundingClientRect();
    var v = currentBoard().view;
    return { x: (clientX - r.left - v.x) / v.scale, y: (clientY - r.top - v.y) / v.scale };
  }

  /* 虚拟化：只渲染视口内元素 */
  function viewportWorldRect() {
    var r = stage.getBoundingClientRect();
    var v = currentBoard().view;
    return {
      minX: -v.x / v.scale,
      minY: -v.y / v.scale,
      maxX: (r.width - v.x) / v.scale,
      maxY: (r.height - v.y) / v.scale
    };
  }
  function isElVisible(el, vr) {
    var pad = 200; // 世界坐标缓冲，避免平移时边缘元素闪一下才出现
    return !(el.x + el.w + pad < vr.minX ||
             el.x - pad > vr.maxX ||
             el.y + el.h + pad < vr.minY ||
             el.y - pad > vr.maxY);
  }
  function cullCanvasDOM() {
    // 平移/缩放后调用：移走视口外的节点，把新进入视口的补回来
    var b = currentBoard();
    var vr = viewportWorldRect();
    var visible = b.elements.filter(function (el) {
      return selection === el.id || editingId === el.id || isElVisible(el, vr);
    });
    var keepIds = new Set(visible.map(function (el) { return el.id; }));
    var mounted = new Map();
    $$('.el', canvas).forEach(function (node) {
      if (!keepIds.has(node.dataset.id)) node.remove();
      else mounted.set(node.dataset.id, node);
    });
    // 从上往下补节点，始终插到下一个更高层元素之前。
    var next = null;
    for (var i = visible.length - 1; i >= 0; i--) {
      var el = visible[i];
      var node = mounted.get(el.id);
      if (!node) {
        node = buildEl(el);
        canvas.insertBefore(node, next);
        if (el.id === selection) node.classList.add('sel');
        if (lasso.active && lasso.els.indexOf(el.id) >= 0) node.classList.add('lasso-sel');
      }
      next = node;
    }
  }

  function onElementPointerDown(e, el, node, handle) {
    if (e.button !== 0) return;
    var isHandle = e.target === handle;
    select(el.id);

    var body = node.querySelector('.body');
    if (!isHandle && body && document.activeElement === body) return; // 正在编辑时保留光标操作

    var active = document.activeElement;
    if (active && active.isContentEditable && active !== body) {
      active.blur();
      if (!node.isConnected) return;
    }

    e.preventDefault();

    var start = screenToWorld(e.clientX, e.clientY);
    var sx = el.x, sy = el.y, sw = el.w, sh = el.h;
    var ratio = el.w / el.h;
    var moved = false;
    var pushed = false;

    function onMove(ev) {
      if (!moved) {
        if (Math.abs(ev.clientX - e.clientX) + Math.abs(ev.clientY - e.clientY) < 4) return;
        moved = true;
        if (!pushed) { pushHistory(); pushed = true; }
      }
      var p = screenToWorld(ev.clientX, ev.clientY);
      if (isHandle) {
        var w = Math.max(60, sw + (p.x - start.x));
        var h = Math.max(38, sh + (p.y - start.y));
        if (el.type === 'image') h = Math.round(w / ratio);
        el.w = Math.round(w);
        el.h = Math.round(h);
        node.style.width = el.w + 'px';
        node.style.height = el.h + 'px';
      } else {
        el.x = Math.round(sx + (p.x - start.x));
        el.y = Math.round(sy + (p.y - start.y));
        node.style.left = el.x + 'px';
        node.style.top = el.y + 'px';
      }
      markDirty();
    }

    function onUp() {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      if (!moved) {
        if (el.type === 'anchorlink') {
          openAnchorTarget(el.targetBoardId, el.targetAnchorId);
          return;
        }
        if (el.type !== 'image') {
          var sameTap = lastTap.id === el.id && (Date.now() - lastTap.t) < 360;
          if (sameTap) {
            lastTap = { id: null, t: 0 };
            focusEl(el.id, false);
          } else {
            lastTap = { id: el.id, t: Date.now() };
          }
        }
      } else {
        persist();
        if (selection === el.id) renderSelbar();
      }
    }

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  }

  function startPan(e) {
    var v = currentBoard().view;
    var sx = e.clientX, sy = e.clientY, ox = v.x, oy = v.y;
    stage.classList.add('panning');

    function move(ev) {
      v.x = ox + (ev.clientX - sx);
      v.y = oy + (ev.clientY - sy);
      applyView();
    }

    function up() {
      stage.classList.remove('panning');
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      persist();
    }

    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }

  function zoomAt(clientX, clientY, factor) {
    var v = currentBoard().view;
    var r = stage.getBoundingClientRect();
    var fx = clientX - r.left;
    var fy = clientY - r.top;
    var wx = (fx - v.x) / v.scale;
    var wy = (fy - v.y) / v.scale;
    var next = clamp(v.scale * factor, 0.2, 3);
    if (next === v.scale) return;
    v.scale = next;
    v.x = fx - wx * v.scale;
    v.y = fy - wy * v.scale;
    applyView();
    persist();
  }

  function zoomCenter(factor) {
    var r = stage.getBoundingClientRect();
    zoomAt(r.left + r.width / 2, r.top + r.height / 2, factor);
  }

  function fitContent() {
    var b = currentBoard();
    var v = b.view;
    var r = stage.getBoundingClientRect();
    if (!b.elements.length) {
      v.scale = 1;
      v.x = 60;
      v.y = 60;
      applyView();
      persist();
      return;
    }
    var minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    b.elements.forEach(function (el) {
      minX = Math.min(minX, el.x);
      minY = Math.min(minY, el.y);
      maxX = Math.max(maxX, el.x + el.w);
      maxY = Math.max(maxY, el.y + el.h);
    });
    var bw = Math.max(1, maxX - minX);
    var bh = Math.max(1, maxY - minY);
    var pad = 90;
    var scale = clamp(Math.min((r.width - pad * 2) / bw, (r.height - pad * 2) / bh), 0.2, 2);
    v.scale = scale;
    v.x = (r.width - bw * scale) / 2 - minX * scale;
    v.y = (r.height - bh * scale) / 2 - minY * scale;
    applyView();
    persist();
  }

  /* ------------------------------ folders ------------------------------ */

  var folderMenu = null;

  function newFolder(parentId) {
    pushHistory();
    var f = { id: uid(), name: '新建文件夹', collapsed: false, parentId: parentId || null };
    state.folders.push(f);
    if (parentId) { var p = findFolder(parentId); if (p) p.collapsed = false; }
    markDirty();
    focusFolderId = f.id;
    renderSidebar();
    return f;
  }

  function findFolder(id) {
    return (state.folders || []).filter(function (f) { return f.id === id; })[0] || null;
  }

  function folderDepth(f) {
    var d = 0, cur = f, guard = 0;
    while (cur && cur.parentId && guard++ < 30) {
      cur = findFolder(cur.parentId);
      if (cur) d++;
    }
    return d;
  }

  function folderSubtree(id) {
    var ids = {};
    ids[id] = true;
    var changed = true;
    while (changed) {
      changed = false;
      (state.folders || []).forEach(function (f) {
        if (f.parentId && ids[f.parentId] && !ids[f.id]) { ids[f.id] = true; changed = true; }
      });
    }
    return ids;
  }

  function indentStr(depth) { return new Array(depth + 1).join('　'); }

  function deleteFolder(id) {
    var f = findFolder(id);
    if (!f) return;
    var kids = state.boards.filter(function (b) { return b.folderId === id; });
    var subs = (state.folders || []).filter(function (x) { return x.parentId === id; });
    var msg = '删除文件夹「' + f.name + '」？';
    if (kids.length || subs.length) {
      msg += '\n里面的 ' + kids.length + ' 个画板' + (subs.length ? '和 ' + subs.length + ' 个子文件夹' : '') + '会移到上一级（内容不会被删除）。';
    }
    if (!window.confirm(msg)) return;
    pushHistory();
    kids.forEach(function (b) { b.folderId = f.parentId || null; });
    subs.forEach(function (s) { s.parentId = f.parentId || null; });
    state.folders = state.folders.filter(function (x) { return x.id !== id; });
    markDirty();
    renderSidebar();
  }

  function moveBoardToFolder(boardId, folderId) {
    var b = state.boards.filter(function (x) { return x.id === boardId; })[0];
    if (!b || b.folderId === folderId) { closeFolderMenu(); return; }
    pushHistory();
    b.folderId = folderId;
    var f = folderId ? findFolder(folderId) : null;
    if (f) f.collapsed = false;
    markDirty();
    closeFolderMenu();
    renderSidebar();
  }

  function moveFolderTo(id, parentId) {
    var f = findFolder(id);
    if (!f || id === parentId) { closeFolderMenu(); return; }
    if (parentId && folderSubtree(id)[parentId]) { toast('不能移动到自己的子文件夹里'); closeFolderMenu(); return; }
    pushHistory();
    f.parentId = parentId || null;
    var p = parentId ? findFolder(parentId) : null;
    if (p) p.collapsed = false;
    markDirty();
    closeFolderMenu();
    renderSidebar();
  }

  function placeFolderMenu(anchor) {
    folderMenu.hidden = false;
    var r = anchor.getBoundingClientRect();
    var mw = folderMenu.offsetWidth, mh = folderMenu.offsetHeight;
    folderMenu.style.left = Math.max(10, Math.min(window.innerWidth - mw - 10, r.right - mw)) + 'px';
    var top = r.bottom + 6;
    if (top + mh > window.innerHeight - 10) top = Math.max(10, r.top - mh - 6);
    folderMenu.style.top = top + 'px';
  }

  function openFolderMenu(anchor, boardId) {
    if (!folderMenu) folderMenu = document.getElementById('folderMenu');
    var b = state.boards.filter(function (x) { return x.id === boardId; })[0];
    folderMenu.innerHTML = '';

    (state.folders || []).forEach(function (f) {
      var btn = document.createElement('button');
      btn.textContent = (b && b.folderId === f.id ? '✓ ' : '') + indentStr(folderDepth(f)) + '📁 ' + f.name;
      btn.addEventListener('click', function () { moveBoardToFolder(boardId, f.id); });
      folderMenu.appendChild(btn);
    });

    if (!(state.folders || []).length) {
      var tip = document.createElement('button');
      tip.disabled = true;
      tip.textContent = '还没有文件夹';
      folderMenu.appendChild(tip);
    }

    var sep = document.createElement('div');
    sep.className = 'menu-sep';
    folderMenu.appendChild(sep);

    if (b && b.folderId) {
      var out = document.createElement('button');
      out.textContent = '移出文件夹';
      out.addEventListener('click', function () { moveBoardToFolder(boardId, null); });
      folderMenu.appendChild(out);
    }

    var nf = document.createElement('button');
    nf.textContent = '＋ 新建文件夹并移入';
    nf.addEventListener('click', function () {
      pushHistory();
      var nf2 = { id: uid(), name: '新建文件夹', collapsed: false, parentId: null };
      state.folders.push(nf2);
      var bb = state.boards.filter(function (x) { return x.id === boardId; })[0];
      if (bb) bb.folderId = nf2.id;
      markDirty();
      closeFolderMenu();
      focusFolderId = nf2.id;
      renderSidebar();
    });
    folderMenu.appendChild(nf);

    placeFolderMenu(anchor);
  }

  /* 文件夹自身的移动 / 新建子文件夹菜单 */
  function openMoveFolderMenu(anchor, folderId) {
    if (!folderMenu) folderMenu = document.getElementById('folderMenu');
    var f = findFolder(folderId);
    if (!f) return;
    folderMenu.innerHTML = '';
    var blocked = folderSubtree(folderId);

    (state.folders || []).forEach(function (x) {
      if (blocked[x.id]) return;
      var btn = document.createElement('button');
      btn.textContent = (x.id === f.parentId ? '✓ ' : '') + indentStr(folderDepth(x)) + '📁 ' + x.name;
      btn.addEventListener('click', function () { moveFolderTo(folderId, x.id); });
      folderMenu.appendChild(btn);
    });

    var sep = document.createElement('div');
    sep.className = 'menu-sep';
    folderMenu.appendChild(sep);

    if (f.parentId) {
      var out = document.createElement('button');
      out.textContent = '移出到根目录';
      out.addEventListener('click', function () { moveFolderTo(folderId, null); });
      folderMenu.appendChild(out);
    }

    var sub = document.createElement('button');
    sub.textContent = '＋ 新建子文件夹';
    sub.addEventListener('click', function () { closeFolderMenu(); newFolder(folderId); });
    folderMenu.appendChild(sub);

    placeFolderMenu(anchor);
  }

  function closeFolderMenu() {
    if (folderMenu) folderMenu.hidden = true;
  }

  /* ------------------------------ boards ------------------------------ */

  function switchBoard(id) {
    if (id === state.activeBoardId) return;
    if (lasso.active) { lasso.els = []; lasso.strokes = []; lasso.path = []; updateLassoBar(); }
    state.activeBoardId = id;
    selection = null;
    editingId = null;
    persist();
    renderAll();
    if (window.innerWidth <= 800) sidebar.classList.remove('open');
  }

  /* ------------------------------ pages (finite) ------------------------------ */

  function switchPage(idx) {
    var b = currentBoard();
    if (b.mode !== 'finite' || !Array.isArray(b.pages)) return;
    if (idx < 0 || idx >= b.pages.length || idx === b.activePage) return;
    if (lasso.active) { lasso.els = []; lasso.strokes = []; lasso.path = []; updateLassoBar(); }
    b.activePage = idx;
    syncPageAlias(b);
    selection = null;
    editingId = null;
    persist();
    renderAll();
  }

  function addPage() {
    var b = currentBoard();
    if (b.mode !== 'finite' || !Array.isArray(b.pages)) return;
    pushHistory();
    b.pages.push({ id: uid(), elements: [], drawings: [] });
    b.activePage = b.pages.length - 1;
    syncPageAlias(b);
    selection = null;
    markDirty();
    renderAll();
    toast('已添加第 ' + b.pages.length + ' 页');
  }

  function delPage() {
    var b = currentBoard();
    if (b.mode !== 'finite' || !Array.isArray(b.pages)) return;
    if (b.pages.length <= 1) { toast('至少保留一页'); return; }
    var p = b.pages[b.activePage];
    if ((p.elements.length || p.drawings.length) &&
        !window.confirm('第 ' + (b.activePage + 1) + ' 页还有内容，确定删除？')) return;
    pushHistory();
    b.pages.splice(b.activePage, 1);
    b.activePage = Math.min(b.activePage, b.pages.length - 1);
    syncPageAlias(b);
    selection = null;
    markDirty();
    renderAll();
  }

  function renderPageBar() {
    var bar = $('#pagebar');
    if (!bar) return;
    var b = currentBoard();
    if (b.mode !== 'finite' || !Array.isArray(b.pages)) { bar.hidden = true; return; }
    bar.hidden = false;
    $('#pageCur').textContent = b.activePage + 1;
    $('#pageTotal').textContent = b.pages.length;
    $('#pagePrev').disabled = b.activePage <= 0;
    $('#pageNext').disabled = b.activePage >= b.pages.length - 1;
    $('#pageDel').disabled = b.pages.length <= 1;
  }

  function newBoard(mode, bg) {
    var b = createBoard('画板 ' + (state.boards.length + 1), mode, bg);
    pushHistory();
    state.boards.push(b);
    state.activeBoardId = b.id;
    selection = null;
    persist();
    renderAll();
    boardTitle.focus();
    boardTitle.select();
  }

  function deleteBoard(id) {
    if (state.boards.length <= 1) { toast('至少保留一个画板'); return; }
    var b = state.boards.find(function (x) { return x.id === id; });
    if (!b) return;
    if (!window.confirm('把画板「' + b.name + '」移到回收站？')) return;
    pushHistory();
    state.boards = state.boards.filter(function (x) { return x.id !== id; });
    b.trashedAt = now();
    state.trashed.unshift(b);
    if (state.activeBoardId === id) {
      state.activeBoardId = state.boards[0].id;
      selection = null;
      editingId = null;
    }
    persist();
    renderAll();
    toast('已移到回收站');
  }

  /* ------------------------------ trash ------------------------------ */

  function trashTime(ts) {
    var d = new Date(ts || Date.now());
    var p = function (n) { return n < 10 ? '0' + n : '' + n; };
    return (d.getMonth() + 1) + '月' + d.getDate() + '日 ' + p(d.getHours()) + ':' + p(d.getMinutes());
  }

  function renderTrash() {
    var list = state.trashed || [];
    var badge = document.getElementById('trashCount');
    if (badge) { badge.textContent = list.length; badge.hidden = !list.length; }
    var box = document.getElementById('trashList');
    if (!box) return;
    box.innerHTML = '';
    if (!list.length) {
      box.innerHTML = '<div class="trash-empty">回收站是空的</div>';
      return;
    }
    list.forEach(function (b) {
      var row = document.createElement('div');
      row.className = 'trash-item';
      var info = document.createElement('div');
      info.className = 'trash-info';
      var nm = document.createElement('div');
      nm.className = 'trash-name';
      nm.textContent = b.name;
      var meta = document.createElement('div');
      meta.className = 'trash-meta';
      meta.textContent = b.elements.length + ' 个元素 · ' + (b.mode === 'finite' ? '有限页' : '无限') + ' · 删除于 ' + trashTime(b.trashedAt);
      info.appendChild(nm);
      info.appendChild(meta);
      var acts = document.createElement('div');
      acts.className = 'trash-actions';
      var rb = document.createElement('button');
      rb.textContent = '恢复';
      rb.addEventListener('click', function () { restoreBoard(b.id); });
      var pb = document.createElement('button');
      pb.className = 'danger';
      pb.textContent = '彻底删除';
      pb.addEventListener('click', function () { purgeBoard(b.id); });
      acts.appendChild(rb);
      acts.appendChild(pb);
      row.appendChild(info);
      row.appendChild(acts);
      box.appendChild(row);
    });
  }

  function restoreBoard(id) {
    var b = (state.trashed || []).filter(function (x) { return x.id === id; })[0];
    if (!b) return;
    pushHistory();
    state.trashed = state.trashed.filter(function (x) { return x.id !== id; });
    if (b.folderId && !findFolder(b.folderId)) b.folderId = null;
    delete b.trashedAt;
    state.boards.push(b);
    markDirty();
    renderAll();
    renderTrash();
    toast('已恢复「' + b.name + '」');
  }

  function purgeBoard(id) {
    var b = (state.trashed || []).filter(function (x) { return x.id === id; })[0];
    if (!b) return;
    if (!window.confirm('彻底删除「' + b.name + '」？该操作不可恢复。')) return;
    pushHistory();
    state.trashed = state.trashed.filter(function (x) { return x.id !== id; });
    persist();
    renderTrash();
    toast('已彻底删除');
  }

  function clearTrash() {
    var n = (state.trashed || []).length;
    if (!n) { toast('回收站已经是空的'); return; }
    if (!window.confirm('清空回收站？其中 ' + n + ' 个画板将被彻底删除，无法恢复。')) return;
    pushHistory();
    state.trashed = [];
    persist();
    renderTrash();
    toast('回收站已清空');
  }

  /* ------------------------------ memos ------------------------------ */

  function renderMemos() {
    var list = state.memos;
    var pending = list.filter(function (m) { return !m.done; }).length;
    var done = list.length - pending;

    memoPending.textContent = pending;
    memoDoneCount.textContent = done;
    memoDot.hidden = pending === 0;

    memoList.innerHTML = '';
    if (!list.length) {
      memoList.innerHTML = '<div class="memo-empty">还没有备忘<br>在上面输入一条，回车即可保存</div>';
      return;
    }

    list.forEach(function (m) {
      var item = document.createElement('div');
      item.className = 'memo-item' + (m.done ? ' done' : '');

      var check = document.createElement('button');
      check.className = 'memo-check';
      check.innerHTML = '✓';
      check.title = m.done ? '标记为未完成' : '标记为已完成';

      var text = document.createElement('div');
      text.className = 'memo-text';
      text.textContent = m.text;

      var del = document.createElement('button');
      del.className = 'memo-del';
      del.textContent = '×';
      del.title = '删除';

      item.appendChild(check);
      item.appendChild(text);
      item.appendChild(del);
      memoList.appendChild(item);

      check.addEventListener('click', function () {
        m.done = !m.done;
        persist();
        renderMemos();
      });

      del.addEventListener('click', function () {
        state.memos = state.memos.filter(function (x) { return x.id !== m.id; });
        persist();
        renderMemos();
      });
    });
  }

  function addMemo() {
    var text = memoInput.value.trim();
    if (!text) return;
    state.memos.unshift({ id: uid(), text: text, done: false, createdAt: now() });
    memoInput.value = '';
    persist();
    renderMemos();
  }

  $('#memoForm').addEventListener('submit', function (e) {
    e.preventDefault();
    addMemo();
  });

  $('#memoOpen').addEventListener('click', function () {
    memoDrawer.classList.add('open');
    setTimeout(function () { memoInput.focus(); }, 260);
  });

  $('#memoClose').addEventListener('click', function () {
    memoDrawer.classList.remove('open');
  });

  $('#clearDone').addEventListener('click', function () {
    var has = state.memos.some(function (m) { return m.done; });
    if (!has) return;
    state.memos = state.memos.filter(function (m) { return !m.done; });
    persist();
    renderMemos();
  });

  /* ------------------------------ pdf / backup ------------------------------ */

  var PRINT = { width: 1122, height: 793, head: 72, areaW: 1026, areaH: 625 };

  function printPageShell(title, meta, pageIndex, total) {
    var page = document.createElement('div');
    page.className = 'print-page';

    var head = document.createElement('div');
    head.className = 'print-head';
    var t = document.createElement('div');
    t.className = 'print-title';
    t.textContent = title;
    var m = document.createElement('div');
    m.className = 'print-meta';
    m.textContent = meta;
    head.appendChild(t);
    head.appendChild(m);

    var area = document.createElement('div');
    area.className = 'print-area';

    var foot = document.createElement('div');
    foot.className = 'print-foot';
    var l = document.createElement('span');
    l.textContent = '私人工作台 · ' + dateStr();
    var r = document.createElement('span');
    r.textContent = total > 1 ? (pageIndex + 1) + ' / ' + total : '';
    foot.appendChild(l);
    foot.appendChild(r);

    page.appendChild(head);
    page.appendChild(area);
    page.appendChild(foot);
    return { page: page, area: area };
  }

  function buildPrintEl(el, bx, by) {
    var d = document.createElement('div');
    d.className = 'p-el p-' + el.type;
    d.style.left = (el.x - bx) + 'px';
    d.style.top = (el.y - by) + 'px';
    d.style.width = el.w + 'px';
    d.style.height = el.h + 'px';

    if (el.type === 'image') {
      var img = document.createElement('img');
      img.src = el.src || assetUrls[el.assetId] || '';
      img.alt = '';
      d.appendChild(img);
      return d;
    }
    if (el.type === 'shape') {
      var clone = nodeById(el.id); var svg = clone && clone.querySelector('svg'); if (svg) d.appendChild(svg.cloneNode(true));
      return d;
    }

    var body = document.createElement('div');
    body.className = 'p-body';
    body.style.fontSize = el.fontSize + 'px';
    body.style.fontWeight = el.bold ? '700' : '400';
    body.style.fontStyle = el.italic ? 'italic' : 'normal';
    body.style.textAlign = el.align || 'left';
    body.textContent = el.text;
    if (el.type === 'text') {
      body.style.color = el.color;
    } else {
      d.style.background = el.color;
      if (el.type === 'sticky') body.style.color = '#3d3620';
      if (el.type === 'tag') body.style.color = '#2b3550';
    }
    d.appendChild(body);
    return d;
  }

  function buildBoardPage(board, index, total) {
    var shell = printPageShell(board.name, dateStr(new Date(board.updatedAt || now())) + ' · ' + board.elements.length + ' 个元素 · 无限画板', index, total);
    var area = shell.area;

    if (!board.elements.length) {
      var empty = document.createElement('div');
      empty.className = 'print-empty';
      empty.textContent = '这个画板还是空的';
      area.appendChild(empty);
      return shell.page;
    }

    var minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    board.elements.forEach(function (el) {
      minX = Math.min(minX, el.x);
      minY = Math.min(minY, el.y);
      maxX = Math.max(maxX, el.x + el.w);
      maxY = Math.max(maxY, el.y + el.h);
    });
    var bw = Math.max(1, maxX - minX);
    var bh = Math.max(1, maxY - minY);
    var scale = Math.min(PRINT.areaW / bw, PRINT.areaH / bh, 1.5);

    var stageEl = document.createElement('div');
    stageEl.className = 'print-stage';
    stageEl.style.width = bw + 'px';
    stageEl.style.height = bh + 'px';
    stageEl.style.transform = 'translate(' + ((PRINT.areaW - bw * scale) / 2) + 'px,' +
      ((PRINT.areaH - bh * scale) / 2) + 'px) scale(' + scale + ')';

    board.elements.forEach(function (el) {
      stageEl.appendChild(buildPrintEl(el, minX, minY));
    });

    area.appendChild(stageEl);
    return shell.page;
  }

  function buildMemoPage(index, total) {
    var shell = printPageShell('备忘录', state.memos.length + ' 条记录 · 私人工作台', index, total);
    var area = shell.area;

    if (!state.memos.length) {
      var empty = document.createElement('div');
      empty.className = 'print-empty';
      empty.textContent = '还没有备忘';
      area.appendChild(empty);
      return shell.page;
    }

    var wrap = document.createElement('div');
    wrap.style.position = 'absolute';
    wrap.style.left = '0';
    wrap.style.top = '12px';
    wrap.style.width = '100%';

    state.memos.forEach(function (m) {
      var row = document.createElement('div');
      row.className = 'p-memo' + (m.done ? ' done' : '');
      var box = document.createElement('div');
      box.className = 'box';
      box.textContent = m.done ? '✓' : '';
      var text = document.createElement('div');
      text.style.flex = '1';
      text.textContent = m.text;
      row.appendChild(box);
      row.appendChild(text);
      wrap.appendChild(row);
    });

    area.appendChild(wrap);
    return shell.page;
  }

  function runPrint(pages) {
    printRoot.innerHTML = '';
    pages.forEach(function (p) { printRoot.appendChild(p); });
    document.body.classList.add('printing');

    var imgs = $$('img', printRoot);
    var waits = imgs.map(function (img) {
      if (img.decode) return img.decode().catch(function () {});
      return Promise.resolve();
    });

    Promise.all(waits).then(function () {
      window.print();
    });
  }

  function exportBoardPDF() {
    var b = currentBoard();
    runPrint([buildBoardPage(b, 0, 1)]);
    toast('在打印窗口选择「另存为 PDF」即可保存');
  }

  function exportAllPDF() {
    var pages = state.boards.map(function (b, i) {
      return buildBoardPage(b, i, state.boards.length);
    });
    runPrint(pages);
    toast('共导出 ' + pages.length + ' 页，请在打印窗口选择「另存为 PDF」');
  }

  function exportMemoPDF() {
    runPrint([buildMemoPage(0, 1)]);
    toast('在打印窗口选择「另存为 PDF」即可保存');
  }

  window.addEventListener('afterprint', function () {
    document.body.classList.remove('printing');
    printRoot.innerHTML = '';
  });

  /* ---------------- 导出 / 导入全量数据 ----------------
     一个 JSON 装下所有画板、回收站、文件夹、锚点、备忘录与截图库图片，
     换机器时导入即可完整恢复，不必依赖 git 同步 panel/data。 */

  function backup() {
    toast('正在打包数据…');
    Promise.all([
      assetTx('assets', 'readonly', function (s) { return s.getAll(); }),
      assetTx('folders', 'readonly', function (s) { return s.getAll(); })
    ]).then(function (r) {
      var jobs = (r[0] || []).map(function (a) {
        return new Promise(function (resolve) {
          var fr = new FileReader();
          fr.onload = function () {
            resolve({ id: a.id, name: a.name, folderId: a.folderId || null, createdAt: a.createdAt || 0, type: a.type, data: fr.result });
          };
          fr.onerror = function () { resolve(null); };
          fr.readAsDataURL(a.blob);
        });
      });
      return Promise.all(jobs).then(function (assets) {
        var snapshot = {
          format: 'panel-backup',
          version: 1,
          exportedAt: now(),
          boards: boardsForStore(),
          trashed: storeBoards(state.trashed),
          folders: state.folders || [],
          activeBoardId: state.activeBoardId,
          memos: state.memos || [],
          assets: assets.filter(Boolean),
          assetFolders: r[1] || []
        };
        var blob = new Blob([JSON.stringify(snapshot)], { type: 'application/json' });
        var url = URL.createObjectURL(blob);
        var a = document.createElement('a');
        a.href = url;
        a.download = '工作台数据-' + dateStr() + '-' + hhmm().replace(':', '') + '.json';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(function () { URL.revokeObjectURL(url); }, 5000);
        /* 统计画板内嵌的图片，避免把「截图库 0 张」误读成图片没导出 */
        var imgCount = 0;
        snapshot.boards.concat(snapshot.trashed).forEach(function (b) {
          var lists = [b.elements || []];
          (b.pages || []).forEach(function (p) { lists.push(p.elements || []); });
          lists.forEach(function (list) {
            list.forEach(function (el) { if (el && el.type === 'image' && el.src) imgCount++; });
          });
        });
        toast('已导出 ' + (blob.size / 1048576).toFixed(1) + ' MB：' + snapshot.boards.length + ' 个画板、画板内 ' + imgCount + ' 张图片、截图库 ' + snapshot.assets.length + ' 张');
      });
    }).catch(function () { toast('导出失败，请重试'); });
  }

  function dataUrlBlob(data) { var p = data.split(','), mime = (p[0].match(/:(.*?);/) || [])[1] || 'image/png', bin = atob(p[1]), arr = new Uint8Array(bin.length); for (var i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i); return new Blob([arr], { type: mime }); }

  /* 导入前先清空截图库，避免备份里已删除的图片继续留在本地 */
  function restoreAssets(data) {
    return Promise.all([
      assetTx('assets', 'readwrite', function (s) { return s.clear(); }),
      assetTx('folders', 'readwrite', function (s) { return s.clear(); })
    ]).then(function () {
      var jobs = (data.assetFolders || []).map(function (f) { return assetTx('folders', 'readwrite', function (s) { return s.put(f); }); });
      return Promise.all(jobs.concat((data.assets || []).map(function (a) {
        if (!a || !a.id || !a.data) return null;
        var blob = dataUrlBlob(a.data);
        return assetTx('assets', 'readwrite', function (s) {
          return s.put({ id: a.id, name: a.name, folderId: a.folderId || null, createdAt: a.createdAt || now(), type: blob.type, blob: blob });
        });
      })));
    });
  }

  function restore(file) {
    var reader = new FileReader();
    reader.onload = function () {
      var data;
      try { data = JSON.parse(reader.result); } catch (e) { toast('无法识别这个备份文件'); return; }
      if (!data || !Array.isArray(data.boards) || !data.boards.length) { toast('无法识别这个备份文件'); return; }
      if (!window.confirm('导入会覆盖当前全部画板、备忘录与截图库，确定继续？')) return;
      var next = normalize(data);
      pushHistory();
      restoreAssets(data).then(function () {
        state = next;
        selection = null;
        editingId = null;
        /* 截图库文件重新上传一遍，保证导入的图片也落到 panel/data/assets */
        serverSync.known = {};
        /* 清掉上次保存签名，保证导入的内容一定写回 panel/data */
        lastSavedSig = '';
        persist();
        renderAll();
        renderAssets();
        toast('已导入 ' + next.boards.length + ' 个画板、回收站 ' + next.trashed.length + ' 个、备忘录 ' + next.memos.length + ' 条、文件夹 ' + next.folders.length + ' 个、截图 ' + (data.assets || []).length + ' 张');
      }).catch(function () { toast('导入失败，请重试'); });
    };
    reader.onerror = function () { toast('读取文件失败'); };
    reader.readAsText(file);
  }

  function clearBoard() {
    var b = currentBoard();
    if (!b.elements.length) { toast('画板已经是空的'); return; }
    var where = b.mode === 'finite' && Array.isArray(b.pages)
      ? '第 ' + (b.activePage + 1) + ' 页'
      : '画板';
    if (!window.confirm('确定清空' + where + '「' + b.name + '」中的所有内容？')) return;
    pushHistory();
    b.elements.length = 0;
    selection = null;
    renderCanvas();
    markDirty();
    toast('已清空');
  }

  /* ------------------------------ menu ------------------------------ */

  function openMenu(anchor) {
    menu.hidden = false;
    var r = anchor.getBoundingClientRect();
    var mw = menu.offsetWidth;
    var mh = menu.offsetHeight;
    var left = Math.max(10, Math.min(window.innerWidth - mw - 10, r.right - mw));
    var top = r.bottom + 8;
    if (top + mh > window.innerHeight - 10) top = Math.max(10, r.top - mh - 8);
    menu.style.left = left + 'px';
    menu.style.top = top + 'px';
  }

  function closeMenu() { menu.hidden = true; }

  $('#moreBtn').addEventListener('click', function (e) {
    e.stopPropagation();
    if (menu.hidden) openMenu(this); else closeMenu();
  });

  menu.addEventListener('click', function (e) {
    var btn = e.target.closest('[data-act]');
    if (!btn) return;
    closeMenu();
    var act = btn.dataset.act;
    if (act === 'pdf-board') exportBoardPDF();
    else if (act === 'pdf-all') exportAllPDF();
    else if (act === 'pdf-memo') exportMemoPDF();
    else if (act === 'backup') backup();
    else if (act === 'restore') restoreInput.click();
    else if (act === 'clear-board') clearBoard();
    else if (act === 'help') helpModal.hidden = false;
  });

  document.addEventListener('pointerdown', function (e) {
    if (menu.hidden) return;
    if (menu.contains(e.target)) return;
    if (e.target.closest('#moreBtn')) return;
    closeMenu();
  }, true);

  $('#helpClose').addEventListener('click', function () { helpModal.hidden = true; });
  helpModal.addEventListener('click', function (e) {
    if (e.target === helpModal) helpModal.hidden = true;
  });

  /* ------------------------------ toolbar / binding ------------------------------ */

  /* 图形下拉：矩形 / 圆形 / 直线 / 箭头 */
  var shapeBtn = $('#shapeBtn');
  var shapeMenu = $('#shapeMenu');
  var shapeLbl = $('#shapeLbl');
  function openShapeMenu() {
    var r = shapeBtn.getBoundingClientRect();
    shapeMenu.hidden = false;
    var mw = shapeMenu.offsetWidth || 150;
    shapeMenu.style.left = Math.max(8, Math.min(window.innerWidth - mw - 8, r.left)) + 'px';
    shapeMenu.style.top = (r.bottom + 6) + 'px';
    syncToolActive();
  }
  function closeShapeMenu() { shapeMenu.hidden = true; }
  shapeBtn.addEventListener('click', function (e) {
    e.stopPropagation();
    if (shapeMenu.hidden) openShapeMenu(); else closeShapeMenu();
  });
  shapeMenu.addEventListener('click', function (e) {
    var b = e.target.closest('[data-shape]');
    if (!b) return;
    closeShapeMenu();
    beginShape(b.dataset.shape);
  });
  document.addEventListener('pointerdown', function (e) {
    if (shapeMenu.hidden) return;
    if (shapeMenu.contains(e.target)) return;
    if (e.target.closest('#shapeBtn')) return;
    closeShapeMenu();
  }, true);

  $$('[data-add]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var kind = btn.dataset.add;
      if (brushState.active) exitBrushMode();
      if (lasso.active) exitLassoMode();
      if (kind === 'text') {
        var c = centerOfViewport();
        addText(c.x - 160, c.y - 40);
      } else if (kind === 'sticky') {
        addSticky();
      } else if (kind === 'tag') {
        addTag();
      } else if (kind === 'image') {
        imageInput.click();
      }
    });
  });

  imageInput.addEventListener('change', function () {
    if (imageInput.files && imageInput.files.length) addImages(imageInput.files);
    imageInput.value = '';
  });
  $('#assetsOpen').addEventListener('click', function () { assetDrawer.classList.add('open'); renderAssets(); });
  $('#assetClose').addEventListener('click', function () {
    assetDrawer.classList.remove('open');
    assetList.textContent = '';
  });
  assetFolder.addEventListener('change', renderAssets);
  $('#assetFolderAdd').addEventListener('click', function () { var name = window.prompt('文件夹名称'); if (!name || !name.trim()) return; assetTx('folders', 'readwrite', function (s) { return s.put({ id: uid(), name: name.trim() }); }).then(renderAssets); });
  $('#assetFolderRename').addEventListener('click', function () { var id = assetFolder.value; if (!id) return; assetTx('folders', 'readonly', function (s) { return s.get(id); }).then(function (f) { var name = window.prompt('文件夹名称', f.name); if (!name || !name.trim()) return; f.name = name.trim(); return assetTx('folders', 'readwrite', function (s) { return s.put(f); }).then(renderAssets); }); });
  $('#assetFolderDelete').addEventListener('click', function () { var id = assetFolder.value; if (!id || !window.confirm('删除文件夹？素材将保留在全部素材中。')) return; Promise.all([assetTx('folders', 'readwrite', function (s) { return s.delete(id); }), assetTx('assets', 'readonly', function (s) { return s.getAll(); }).then(function (all) { return Promise.all(all.filter(function (a) { return a.folderId === id; }).map(function (a) { a.folderId = null; return assetTx('assets', 'readwrite', function (s) { return s.put(a); }); })); })]).then(function () { assetFolder.value = ''; renderAssets(); }); });
  $('#assetList').addEventListener('click', function (e) {
    var ins = e.target.closest('[data-insert]'), del = e.target.closest('[data-delete]');
    if (ins) insertAsset(ins.dataset.insert);
    if (del && window.confirm('删除该素材？')) assetTx('assets', 'readwrite', function (s) { return s.delete(del.dataset.delete); }).then(renderAssets);
  });
  $('#assetUpload').addEventListener('click', function () { assetInput.click(); });
  $('#captureScreen').addEventListener('click', function () {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) { toast('当前浏览器不支持屏幕截取'); return; }
    navigator.mediaDevices.getDisplayMedia({ video: true }).then(function (stream) { var video = document.createElement('video'); video.srcObject = stream; return video.play().then(function () { var c = document.createElement('canvas'); c.width = video.videoWidth; c.height = video.videoHeight; c.getContext('2d').drawImage(video, 0, 0); return new Promise(function (resolve) { c.toBlob(resolve, 'image/png'); }); }).then(function (blob) { stream.getTracks().forEach(function (t) { t.stop(); }); if (blob) saveAssets([new File([blob], '截图-' + dateStr() + '.png', { type: 'image/png' })], assetFolder.value); }); }).catch(function () { toast('未能截取屏幕'); });
  });
  $('#assetInput').addEventListener('change', function () { if (this.files.length) saveAssets(this.files, assetFolder.value); this.value = ''; });

  restoreInput.addEventListener('change', function () {
    if (restoreInput.files && restoreInput.files[0]) restore(restoreInput.files[0]);
    restoreInput.value = '';
  });

  /* 侧边栏：导出 / 导入全量数据 */
  $('#exportDataBtn').addEventListener('click', backup);
  $('#importDataBtn').addEventListener('click', function () { restoreInput.click(); });

  /* ---------------- 新建画板弹窗 ---------------- */
  var popMode = 'infinite';
  var popBg   = 'dot';
  var popBgByMode = { infinite: 'dot', finite: 'blank' };

  function openNewBoardPop() {
    popMode = 'infinite';
    popBg   = 'dot';
    $$('#popMode .chip').forEach(function (c) { c.classList.toggle('active', c.dataset.mode === popMode); });
    $$('#popBg .bg-swatch').forEach(function (s) { s.classList.toggle('active', s.dataset.bg === popBg); });
    $('#newBoardPop').hidden = false;
  }
  function closeNewBoardPop() { $('#newBoardPop').hidden = true; }

  $('#addBoardBtn').addEventListener('click', openNewBoardPop);
  $('#newFolderBtn').addEventListener('click', function () { newFolder(null); });
  $('#trashBtn').addEventListener('click', function () { renderTrash(); $('#trashModal').hidden = false; });
  $('#trashClose').addEventListener('click', function () { $('#trashModal').hidden = true; });
  $('#trashClear').addEventListener('click', clearTrash);
  $('#trashModal').addEventListener('click', function (e) { if (e.target === this) this.hidden = true; });
  document.addEventListener('pointerdown', function (e) {
    if (!folderMenu || folderMenu.hidden) return;
    if (folderMenu.contains(e.target)) return;
    if (e.target.closest('.board-move') || e.target.closest('.folder-rename')) return;
    closeFolderMenu();
  }, true);
  window.addEventListener('blur', closeFolderMenu);
  $('#newBoardCancel').addEventListener('click', closeNewBoardPop);
  $('#popMode').addEventListener('click', function (e) {
    var c = e.target.closest('.chip'); if (!c) return;
    popMode = c.dataset.mode;
    popBg = popBgByMode[popMode] || 'dot';
    $$('#popMode .chip').forEach(function (x) { x.classList.toggle('active', x === c); });
    $$('#popBg .bg-swatch').forEach(function (s) { s.classList.toggle('active', s.dataset.bg === popBg); });
  });
  $('#popBg').addEventListener('click', function (e) {
    var s = e.target.closest('.bg-swatch'); if (!s) return;
    popBg = s.dataset.bg;
    popBgByMode[popMode] = popBg;
    $$('#popBg .bg-swatch').forEach(function (x) { x.classList.toggle('active', x === s); });
  });
  $('#newBoardOk').addEventListener('click', function () {
    newBoard(popMode, popBg);
    closeNewBoardPop();
  });
  document.addEventListener('pointerdown', function (e) {
    if ($('#newBoardPop').hidden) return;
    if ($('#newBoardPop').contains(e.target)) return;
    if (e.target === $('#addBoardBtn')) return;
    closeNewBoardPop();
  }, true);

  /* ---------------- 顶部"换背景"下拉 ---------------- */
  $('#bgBtn').addEventListener('click', function (e) {
    e.stopPropagation();
    if ($('#bgMenu')) { $('#bgMenu').hidden = !$('#bgMenu').hidden; return; }
    var m = document.createElement('div');
    m.className = 'menu';
    m.id = 'bgMenu';
    var current = currentBoard().bg;
    ['blank', 'dot', 'grid', 'line'].forEach(function (b) {
      var label = ({ blank: '空白', dot: '点阵', grid: '方格', line: '横线' })[b];
      var btn = document.createElement('button');
      btn.textContent = (b === current ? '✓  ' : '   ') + label;
      btn.addEventListener('click', function () {
        currentBoard().bg = b;
        markDirty();
        applyView();
        m.hidden = true;
      });
      m.appendChild(btn);
    });
    document.body.appendChild(m);
    var r = $('#bgBtn').getBoundingClientRect();
    m.style.left = Math.max(10, Math.min(window.innerWidth - 240, r.left)) + 'px';
    m.style.top = (r.bottom + 8) + 'px';
  });
  document.addEventListener('pointerdown', function (e) {
    var m = $('#bgMenu'); if (!m || m.hidden) return;
    if (m.contains(e.target)) return;
    if (e.target.closest('#bgBtn')) return;
    m.hidden = true;
  }, true);

  /* ---------------- 画笔绑定 ---------------- */
  $('#brushBtn').addEventListener('click', function () {
    if (brushState.active) exitBrushMode(); else enterBrushMode();
  });

  $('#undoBtn').addEventListener('click', function () { undo(); });
  $('#redoBtn').addEventListener('click', function () { redo(); });

  /* ---------------- 套索选择绑定 ---------------- */
  $('#lassoBtn').addEventListener('click', function () {
    if (lasso.active) exitLassoMode(); else enterLassoMode();
  });
  $('#lsDup').addEventListener('click', lassoDuplicate);
  $('#lsDel').addEventListener('click', lassoDelete);
  $('#lsCancel').addEventListener('click', function () { clearLassoSelection(); });

  // paintCanvas pointer events
  document.addEventListener('DOMContentLoaded', function () {}); // no-op, paintCanvas referenced later
  var _pcEvtsBound = false;
  function bindPaintCanvasEvents() {
    if (_pcEvtsBound || !paintCanvas) return;
    _pcEvtsBound = true;
    paintCanvas.addEventListener('pointerdown', onBrushDown);
    paintCanvas.addEventListener('pointermove', onBrushMove);
    paintCanvas.addEventListener('pointercancel', onBrushUp);
    /* 套索选择（与画笔互斥） */
    paintCanvas.addEventListener('pointerdown', onLassoDown);
    paintCanvas.addEventListener('pointermove', onLassoMove);
    paintCanvas.addEventListener('pointercancel', onLassoUp);
    paintCanvas.addEventListener('pointerleave', function () {
      if (!brushState.active || brushState.tool !== 'eraser') return;
      brushState.hover = null;
      if (!brushState.stroke) scheduleHoverPaint();
    });
    /* 不监听 pointerleave：鼠标经过浮层或快速移动会误判为收笔，导致笔迹断续 */
    window.addEventListener('pointerup', function (e) {
      if (brushState.active && brushState.stroke) onBrushUp(e);
      if (lasso.active && (lasso.drawing || lasso.moving)) onLassoUp(e);
    });
  }

  // brushbar controls
  $('#brushbar').addEventListener('click', function (e) {
    var btnTool = e.target.closest('[data-tool]');
    if (btnTool) {
      setBrushTool(btnTool.dataset.tool);
      return;
    }
    var sw = e.target.closest('.swatch-brush');
    if (sw) {
      brushState.color = sw.dataset.color;
      $('#brushColor').value = sw.dataset.color;
      syncBrushSubUI();
      return;
    }
    var clearBtn = e.target.closest('#brushClear');
    if (clearBtn) {
      if (!currentBoard().drawings.length) return;
      if (!window.confirm('确定清空当前页上的所有笔迹？')) return;
      pushHistory();
      currentBoard().drawings.length = 0;
      markDirty();
      drawPaint();
      return;
    }
    var exitBtn = e.target.closest('#brushExit');
    if (exitBtn) exitBrushMode();
  });

  /* 画笔工具栏可拖动：拖左侧握把或空白处移动，位置记在本地 */
  (function () {
    var bar = $('#brushbar');
    var grip = $('#brushGrip');
    var POS_KEY = 'panel-brushbar-pos-v1';
    var pos = null;
    try { pos = JSON.parse(localStorage.getItem(POS_KEY) || 'null'); } catch (e) { pos = null; }

    function paint() {
      if (!pos) return;
      bar.style.left = pos.left + 'px';
      bar.style.top = pos.top + 'px';
      bar.style.transform = 'none';
    }
    function clampToStage() {
      if (!pos) return;
      var sr = stage.getBoundingClientRect(), r = bar.getBoundingClientRect();
      var left = clamp(pos.left, 0, Math.max(0, sr.width - r.width));
      var top = clamp(pos.top, 0, Math.max(0, sr.height - r.height));
      if (left !== pos.left || top !== pos.top) { pos = { left: left, top: top }; paint(); }
    }
    function savePos() {
      try { localStorage.setItem(POS_KEY, JSON.stringify(pos || { left: 0, top: 0 })); } catch (e) { /* ignore */ }
    }

    bar.addEventListener('pointerdown', function (e) {
      if (e.button !== 0) return;
      var fromGrip = e.target === grip || e.target.closest('#brushGrip');
      if (!fromGrip && e.target.closest('button, input, .bs-group')) return;
      e.preventDefault();
      var sr = stage.getBoundingClientRect(), r = bar.getBoundingClientRect();
      var ox = e.clientX - r.left, oy = e.clientY - r.top, w = r.width, h = r.height;
      bar.classList.add('dragging');
      function mv(ev) {
        pos = {
          left: clamp(ev.clientX - sr.left - ox, 0, Math.max(0, sr.width - w)),
          top: clamp(ev.clientY - sr.top - oy, 0, Math.max(0, sr.height - h))
        };
        paint();
      }
      function up() {
        window.removeEventListener('pointermove', mv);
        window.removeEventListener('pointerup', up);
        bar.classList.remove('dragging');
        savePos();
      }
      window.addEventListener('pointermove', mv);
      window.addEventListener('pointerup', up);
    });

    // 显示时套用保存的位置，并防止窗口变化后超出画布
    new MutationObserver(function () {
      if (bar.hidden) return;
      paint();
      requestAnimationFrame(clampToStage);
    }).observe(bar, { attributes: true, attributeFilter: ['hidden'] });
    window.addEventListener('resize', function () { if (!bar.hidden) clampToStage(); });
    paint();
  })();

  $('#brushColor').addEventListener('input', function () {
    brushState.color = this.value;
    syncBrushSubUI();
  });
  $('#brushW').addEventListener('input', function () {
    brushState.width = parseInt(this.value) || 2;
    $('#brushWLabel').textContent = brushState.width + 'px';
    syncBrushSubUI();
  });
  $('#eraserW').addEventListener('input', function () {
    brushState.eraserWidth = parseInt(this.value) || 16;
    $('#eraserWLabel').textContent = brushState.eraserWidth + 'px';
    syncBrushSubUI();
    if (!brushState.stroke) drawPaint();
  });

  // window resize: 画布尺寸必须跟 stage 保持一致，否则窗口变化后笔迹会错位/残留
  window.addEventListener('resize', function () {
    if (!paintCanvas) return;
    resizePaintCanvas();
    drawPaint();
  });

  $('#zoomIn').addEventListener('click', function () { zoomCenter(1.2); });
  $('#zoomOut').addEventListener('click', function () { zoomCenter(1 / 1.2); });
  $('#zoomReset').addEventListener('click', function () {
    var v = currentBoard().view;
    var r = stage.getBoundingClientRect();
    var wx = (r.width / 2 - v.x) / v.scale;
    var wy = (r.height / 2 - v.y) / v.scale;
    v.scale = 1;
    v.x = r.width / 2 - wx;
    v.y = r.height / 2 - wy;
    applyView();
    persist();
  });
  $('#zoomFit').addEventListener('click', fitContent);

  /* 页面导航 */
  $('#pagePrev').addEventListener('click', function () { switchPage(currentBoard().activePage - 1); });
  $('#pageNext').addEventListener('click', function () { switchPage(currentBoard().activePage + 1); });
  $('#pageAdd').addEventListener('click', addPage);
  $('#pageDel').addEventListener('click', delPage);

  boardTitle.addEventListener('input', function () {
    var b = currentBoard();
    b.name = boardTitle.value;
    b.updatedAt = now();
    persist();
    renderSidebar();
  });

  boardTitle.addEventListener('blur', function () {
    var b = currentBoard();
    if (!b.name.trim()) {
      b.name = '未命名画板';
      boardTitle.value = b.name;
      persist();
      renderSidebar();
    }
  });

  boardTitle.addEventListener('keydown', function (e) {
    if (e.key === 'Enter') boardTitle.blur();
  });

  $('#menuBtn').addEventListener('click', function () {
    sidebar.classList.toggle('open');
  });

  /* 文字里的网址显示为链接样式（蓝色下划线），底层内容仍是纯文本 */
  function paintBodyLinks(body, text) {
    var src = String(text == null ? '' : text);
    if (!/https?:\/\/|www\./i.test(src)) {
      if (body.textContent !== src) body.textContent = src;
      return;
    }
    var html = src
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/(https?:\/\/[^\s<>"'）)】]+|www\.[^\s<>"'）)】]+)/gi, '<span class="text-link">$1</span>');
    body.innerHTML = html;
  }

  /* 文字里的网址：按住 Ctrl 左键点击直接在新标签页打开 */
  function urlAtPoint(x, y) {
    var range = null;
    if (document.caretRangeFromPoint) range = document.caretRangeFromPoint(x, y);
    else if (document.caretPositionFromPoint) {
      var pos = document.caretPositionFromPoint(x, y);
      if (pos) { range = document.createRange(); range.setStart(pos.offsetNode, pos.offset); }
    }
    if (!range) return null;
    var node = range.startContainer;
    if (node.nodeType !== 3) return null;
    if (!node.parentElement || !node.parentElement.closest('.el')) return null;
    var re = /(https?:\/\/[^\s<>"'）)】]+|www\.[^\s<>"'）)】]+)/gi;
    var m;
    while ((m = re.exec(node.nodeValue || ''))) {
      if (range.startOffset >= m.index && range.startOffset <= m.index + m[0].length) {
        return /^https?:\/\//i.test(m[0]) ? m[0] : 'https://' + m[0];
      }
    }
    return null;
  }

  stage.addEventListener('pointerdown', function (e) {
    if (e.button !== 0 || !e.ctrlKey) return;
    var url = urlAtPoint(e.clientX, e.clientY);
    if (!url) return;
    e.preventDefault();
    e.stopPropagation();
    window.open(url, '_blank', 'noopener');
  }, true);

  document.addEventListener('keydown', function (e) { if (e.key === 'Control') stage.classList.add('ctrl-down'); });
  document.addEventListener('keyup', function (e) { if (e.key === 'Control') stage.classList.remove('ctrl-down'); });
  window.addEventListener('blur', function () { stage.classList.remove('ctrl-down'); });

  /* 图形模式在捕获阶段接管指针：即使起点落在图片/文字等元素上也能直接绘制 */
  stage.addEventListener('pointerdown', function (e) {
    if (!pendingShape || e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    startShapeDraw(e);
  }, true);

  stage.addEventListener('pointerdown', function (e) {
    var blankTarget = e.target === stage || e.target === canvas || e.target === paintCanvas || e.target.classList.contains('page-sheet');
    if (e.button === 0 && pendingShape && blankTarget) { e.preventDefault(); e.stopPropagation(); startShapeDraw(e); return; }
    /* 右键拖动画布在图形/图片上也生效：右键按住拖动 = 平移 */
    if (e.button === 2 && !spaceHeld) {
      e.preventDefault();
      var sx = e.clientX, sy = e.clientY, point = screenToWorld(sx, sy), moved = false;
      var v = currentBoard().view, ox = v.x, oy = v.y;
      function rm(ev) { var dx = ev.clientX - sx, dy = ev.clientY - sy; if (Math.sqrt(dx * dx + dy * dy) > 6) moved = true; if (moved) { v.x = ox + dx; v.y = oy + dy; applyView(); } }
      function ru() { window.removeEventListener('pointermove', rm); window.removeEventListener('pointerup', ru); if (moved) persist(); else showContextPalette(sx, sy, point); }
      window.addEventListener('pointermove', rm); window.addEventListener('pointerup', ru); return;
    }
    if (!blankTarget) return;
    if (e.button === 1 || spaceHeld) {
      e.preventDefault();
      startPan(e);
      return;
    }
    if (e.button === 0) {
      clearSelection();
      startPan(e);
    }
  });

  stage.addEventListener('dblclick', function (e) {
    /* 画笔/套索/图形工具进行中时，双击不创建文字框 */
    if (brushState.active || lasso.active || pendingShape) return;
    var blank = e.target === stage || e.target === canvas || e.target === paintCanvas || (e.target.classList && e.target.classList.contains('page-sheet'));
    if (!blank) return;
    var p = screenToWorld(e.clientX, e.clientY);
    addText(p.x - 20, p.y - 18);
  });

  stage.addEventListener('wheel', function (e) {
    e.preventDefault();

    /* Shift + 滚轮：整屏平移 */
    if (e.shiftKey) {
      var v = currentBoard().view;
      v.x -= (e.deltaX || e.deltaY);
      applyView();
      persist();
      return;
    }

    /* 普通滚轮 / Ctrl+滚轮：以鼠标位置为中心缩放 */
    var d = e.deltaY;
    if (e.deltaMode === 1) d *= 33;        // 行模式
    else if (e.deltaMode === 2) d *= 100;  // 页模式
    if (!d) return;
    zoomAt(e.clientX, e.clientY, Math.pow(0.9988, d));
  }, { passive: false });

  /* 当前生效的工具：画笔模式 / 套索模式 / 待绘制的图形 */
  function activeToolKey() {
    if (brushState.active) return 'brush';
    if (lasso.active) return 'lasso';
    return pendingShape || '';
  }
  function syncToolActive() {
    var key = activeToolKey();
    $$('#contextPalette [data-tool]').forEach(function (b) {
      var t = b.dataset.tool;
      b.classList.toggle('active', t === 'shape' ? !!pendingShape : t === key);
    });
    $$('#contextSub [data-shape]').forEach(function (b) {
      b.classList.toggle('active', b.dataset.shape === pendingShape);
    });
    $$('#shapeMenu [data-shape]').forEach(function (b) {
      b.classList.toggle('active', b.dataset.shape === pendingShape);
    });
    if (shapeBtn) {
      shapeBtn.classList.toggle('primary', !!pendingShape);
      shapeLbl.textContent = pendingShape ? (shapeNames[pendingShape] || '图形') : '图形';
    }
  }
  var PALETTE_ROOT = '<button data-tool="text">文字</button><button data-tool="sticky">便签</button><button data-tool="tag">标签</button><button data-tool="jump">跳转锚点</button><button data-tool="image">图片</button><button data-tool="shape">图形 ▸</button><button data-tool="brush">画笔</button><button data-tool="lasso">套索</button><button data-tool="anchor">锚点</button><button data-tool="bg">背景</button><button data-tool="assets">截图库</button>';
  var PALETTE_SHAPES = '<button data-shape="rect">矩形</button><button data-shape="ellipse">圆形</button><button data-shape="line">直线</button><button data-shape="arrow">箭头</button>';

  var contextSubTimer = null;

  function hideContextSub() {
    clearTimeout(contextSubTimer);
    var s = $('#contextSub');
    if (s) s.hidden = true;
  }

  var BRUSH_SWATCHES = ['#1c2130', '#b5442b', '#2b6cb0', '#2f855a', '#7c4d9e'];

  function brushSubHtml() {
    return '<div class="ctx-bs-row">' +
        '<button data-brush-tool="brush">画笔</button>' +
        '<button data-brush-tool="eraser">橡皮</button>' +
      '</div>' +
      '<div class="ctx-bs-swatches">' +
        BRUSH_SWATCHES.map(function (c) {
          return '<button class="ctx-swatch" data-color="' + c + '" style="background:' + c + '"></button>';
        }).join('') +
        '<input type="color" id="ctxBrushColor" value="' + brushState.color + '" title="自定义颜色">' +
      '</div>' +
      '<div class="ctx-bs-size"><span id="ctxBrushWLabel"></span><input type="range" id="ctxBrushW"></div>' +
      '<div class="ctx-bs-row">' +
        '<button data-brush-act="clear">清空</button>' +
        '<button data-brush-act="exit" title="退出画笔">退出</button>' +
      '</div>';
  }

  function syncBrushSubUI() {
    var s = $('#contextSub');
    if (!s || s.hidden || s.dataset.mode !== 'brush') return;
    $$('#contextSub [data-brush-tool]').forEach(function (b) {
      b.classList.toggle('active', b.dataset.brushTool === brushState.tool);
    });
    $$('#contextSub .ctx-swatch').forEach(function (b) {
      b.classList.toggle('active', b.dataset.color === brushState.color);
    });
    var cc = $('#ctxBrushColor');
    if (cc) cc.value = brushState.color;
    var r = $('#ctxBrushW');
    if (r) {
      r.min = brushState.tool === 'eraser' ? 4 : 1;
      r.max = brushState.tool === 'eraser' ? 80 : 30;
      r.value = currentBrushWidth();
      var lbl = $('#ctxBrushWLabel');
      if (lbl) lbl.textContent = currentBrushWidth() + 'px';
    }
  }

  function ensureBrushMode() {
    if (!brushState.active) enterBrushMode();
  }

  function showContextSub(anchorBtn, mode) {
    var m = $('#contextPalette'), s = $('#contextSub');
    if (!m || m.hidden) return;
    clearTimeout(contextSubTimer);
    mode = mode === 'brush' ? 'brush' : 'shape';
    s.dataset.mode = mode;
    s.classList.toggle('brush', mode === 'brush');
    s.innerHTML = mode === 'brush' ? brushSubHtml() : PALETTE_SHAPES;
    s.hidden = false;
    var mr = m.getBoundingClientRect();
    var ar = anchorBtn ? anchorBtn.getBoundingClientRect() : mr;
    var sw = s.offsetWidth || 100, sh = s.offsetHeight;
    var left = mr.right + 4;
    if (left + sw > window.innerWidth - 8) left = Math.max(8, mr.left - sw - 4);
    /* 与「图形」当前行对齐，鼠标横移即可进入子菜单，不用沿行号逐级走 */
    var top = Math.min(Math.max(8, ar.top), Math.max(8, window.innerHeight - sh - 8));
    s.style.left = left + 'px';
    s.style.top = top + 'px';
    syncToolActive();
  }

  /* 有工具处于选中状态时，右键用于取消工具，而不是弹出工具面板 */
  function cancelActiveTools() {
    var active = false;
    if (pendingShape) { pendingShape = null; active = true; }
    if (brushState.active) { exitBrushMode(); active = true; }
    if (lasso.active) { exitLassoMode(); active = true; }
    if (active) syncToolActive();
    return active;
  }

  function showContextPalette(x, y, point) {
    if (cancelActiveTools()) return;
    var m = $('#contextPalette');
    hideContextSub();
    m.innerHTML = PALETTE_ROOT;
    m.hidden = false;
    var mw = m.offsetWidth, mh = m.offsetHeight;
    m.style.left = Math.max(8, Math.min(window.innerWidth - mw - 8, x)) + 'px';
    m.style.top = Math.max(8, Math.min(window.innerHeight - mh - 8, y)) + 'px';
    m.dataset.x = point.x;
    m.dataset.y = point.y;
    syncToolActive();
  }

  /* 悬停「图形」/「画笔」在右侧展开对应的一列；点击也可展开（触屏） */
  $('#contextPalette').addEventListener('mouseover', function (e) {
    var b = e.target.closest('[data-tool]');
    if (b && b.dataset.tool === 'shape') showContextSub(b, 'shape');
    else if (b && b.dataset.tool === 'brush') showContextSub(b, 'brush');
    /* 经过其他行时不关闭子菜单，避免必须按行号逐级移动 */
  });
  $('#contextPalette').addEventListener('mouseleave', function () {
    clearTimeout(contextSubTimer);
    contextSubTimer = setTimeout(function () {
      var s = $('#contextSub');
      if (s && !s.hidden && !s.matches(':hover')) s.hidden = true;
    }, 260);
  });
  $('#contextSub').addEventListener('mouseenter', function () { clearTimeout(contextSubTimer); });
  $('#contextSub').addEventListener('mouseleave', function () { this.hidden = true; });
  $('#contextSub').addEventListener('click', function (e) {
    var m = $('#contextPalette');
    if (this.dataset.mode === 'brush') {
      var bt = e.target.closest('[data-brush-tool]');
      if (bt) { ensureBrushMode(); setBrushTool(bt.dataset.brushTool); syncBrushSubUI(); return; }
      var sw = e.target.closest('.ctx-swatch');
      if (sw) {
        ensureBrushMode();
        brushState.color = sw.dataset.color;
        $('#brushColor').value = brushState.color;
        syncBrushSubUI();
        return;
      }
      var act = e.target.closest('[data-brush-act]');
      if (!act) return;
      var a = act.dataset.brushAct;
      if (a === 'clear') {
        if (!currentBoard().drawings.length) { toast('当前页没有笔迹'); return; }
        if (!window.confirm('确定清空当前页上的所有笔迹？')) return;
        pushHistory();
        currentBoard().drawings.length = 0;
        markDirty();
        drawPaint();
      } else if (a === 'exit') {
        exitBrushMode();
        m.hidden = true;
        hideContextSub();
      }
      return;
    }
    var b = e.target.closest('[data-shape]'); if (!b) return;
    var x = Number(m.dataset.x), y = Number(m.dataset.y);
    m.hidden = true;
    hideContextSub();
    beginShape(b.dataset.shape, { x: x, y: y });
  });

  /* 画笔子菜单里的颜色 / 粗细实时同步到画笔栏与笔触 */
  $('#contextSub').addEventListener('input', function (e) {
    if (e.target.id === 'ctxBrushW') {
      ensureBrushMode();
      setActiveBrushWidth(parseInt(e.target.value, 10) || 1);
      syncBrushSubUI();
    } else if (e.target.id === 'ctxBrushColor') {
      ensureBrushMode();
      brushState.color = e.target.value;
      $('#brushColor').value = e.target.value;
      syncBrushSubUI();
    }
  });
  $('#contextPalette').addEventListener('click', function (e) {
    var b = e.target.closest('[data-tool]'); if (!b) return;
    var m = this, x = Number(m.dataset.x), y = Number(m.dataset.y), tool = b.dataset.tool;
    if (tool === 'shape') { showContextSub(b, 'shape'); return; }
    if (tool === 'brush') {
      if (brushState.active) { m.hidden = true; hideContextSub(); exitBrushMode(); return; }
      enterBrushMode();
      showContextSub(b, 'brush');
      return;
    }
    m.hidden = true;
    hideContextSub();
    if (tool === 'text') addText(x, y);
    else if (tool === 'sticky') { addSticky(); var el = currentBoard().elements[currentBoard().elements.length - 1]; el.x = x; el.y = y; syncNode(el); }
    else if (tool === 'tag') { addTag(); var tag = currentBoard().elements[currentBoard().elements.length - 1]; tag.x = x; tag.y = y; syncNode(tag); }
    else if (tool === 'image') $('#assetInput').click();
    else if (tool === 'lasso') { if (lasso.active) exitLassoMode(); else enterLassoMode(); }
    else if (tool === 'bg') $('#bgBtn').click();
    else if (tool === 'assets') $('#assetsOpen').click();
    else if (tool === 'anchor') openAnchorPanel();
    else if (tool === 'jump') openJumpPicker();
  });
  /* 画布区域一律屏蔽浏览器原生右键菜单；capture 阶段执行，避免被其他处理器中断 */
  function blockNativeContextMenu(e) {
    if (e.target && e.target.closest && e.target.closest('#stage')) e.preventDefault();
  }
  document.addEventListener('contextmenu', blockNativeContextMenu, true);
  document.addEventListener('pointerdown', function (e) {
    var m = $('#contextPalette'), s = $('#contextSub');
    if (!m.hidden && !m.contains(e.target) && !(s && s.contains(e.target))) m.hidden = true;
    if (s && !s.hidden && !s.contains(e.target) && !m.contains(e.target)) s.hidden = true;
  }, true);

  /* 拖动画布时禁止浏览器原生拖拽/文本选择：
     否则会把图片或选中文字拖到标签栏，触发浏览器新开页面。
     锚点面板里的行本身要能拖，所以放行面板内部 */
  function inAnchorPanel(t) {
    return !!(t && t.closest && t.closest('.anchor-panel'));
  }
  stage.addEventListener('dragstart', function (e) {
    if (inAnchorPanel(e.target)) return;
    e.preventDefault();
  });
  stage.addEventListener('selectstart', function (e) {
    if (editingId || inAnchorPanel(e.target)) return;
    e.preventDefault();
  });

  /* drag & drop images */
  ['dragenter', 'dragover'].forEach(function (t) {
    document.addEventListener(t, function (e) {
      if (e.dataTransfer && Array.prototype.indexOf.call(e.dataTransfer.types || [], 'Files') >= 0) {
        e.preventDefault();
        e.dataTransfer.dropEffect = 'copy';
      }
    });
  });

  document.addEventListener('drop', function (e) {
    if (!e.dataTransfer || !e.dataTransfer.files || !e.dataTransfer.files.length) return;
    e.preventDefault();
    var files = Array.prototype.slice.call(e.dataTransfer.files).filter(function (f) {
      return f.type && f.type.indexOf('image/') === 0;
    });
    if (files.length) {
      var r = stage.getBoundingClientRect();
      if (e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom) {
        var p = screenToWorld(e.clientX, e.clientY);
        addImages(files, p);
      } else {
        addImages(files);
      }
    }
  });

  /* 文字框粘贴后兜底：若浏览器粘成了链接，替换成网址纯文本 */
  document.addEventListener('paste', function () {
    var body = document.activeElement && document.activeElement.closest
      ? document.activeElement.closest('.el .body') : null;
    if (!body) return;
    setTimeout(function () {
      var links = body.querySelectorAll('a');
      if (!links.length) return;
      Array.prototype.forEach.call(links, function (a) {
        var url = a.getAttribute('href') || a.textContent || '';
        a.replaceWith(document.createTextNode(url));
      });
      body.dispatchEvent(new Event('input', { bubbles: true }));
    }, 0);
  }, true);

  /* paste：优先使用系统剪贴板（图片 / 外部文字），
     只有系统剪贴板没有可用内容时才用画板内部复制的元素 */
  var lastPasteAt = 0;
  var pasteKeyAt = 0;
  document.addEventListener('paste', function (e) {
    lastPasteAt = now();
    if (document.activeElement && document.activeElement.isContentEditable) return;
    var cd = e.clipboardData;
    if (!cd) return;
    var files = [];
    var items = cd.items || [];
    for (var i = 0; i < items.length; i++) {
      if (items[i].type && items[i].type.indexOf('image/') === 0) {
        var f = items[i].getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length) {
      e.preventDefault();
      addImages(files);
      return;
    }
    var text = '';
    try { text = cd.getData('text/plain') || ''; } catch (err) { text = ''; }
    /* 画板里 Ctrl+C 写进剪贴板的是带 panelElement 的 JSON */
    var marker = text.indexOf('{"panelElement"');
    if (marker >= 0 && marker < 2) {
      e.preventDefault();
      var data = null;
      try { data = JSON.parse(text).panelElement; } catch (err2) { data = null; }
      if (data) { elClipboard = data; pasteElement(data); }
      else if (elClipboard) pasteElement();
      return;
    }
    if (text.trim()) {
      e.preventDefault();
      pastePlainText(text);
      return;
    }
    if (elClipboard) {
      e.preventDefault();
      pasteElement();
    }
  });

  /* keyboard */
  window.addEventListener('keydown', function (e) {
    var ae = document.activeElement;
    var typing = !!ae && (ae.isContentEditable || /^(input|textarea)$/i.test(ae.tagName));

    if (e.code === 'Space' && !typing) {
      if (!spaceHeld) {
        spaceHeld = true;
        stage.classList.add('space');
      }
      e.preventDefault();
      return;
    }

    if (e.key === 'Escape') {
      if (editingId) {
        var en = nodeById(editingId);
        var eb = en && en.querySelector('.body');
        if (eb) eb.blur();
        return;
      }
      if (lasso.active) {
        if (lasso.els.length || lasso.strokes.length) clearLassoSelection();
        else exitLassoMode();
        return;
      }
      if (brushState.active) { exitBrushMode(); return; }
      if (pendingShape) { cancelShape(); return; }
      clearSelection();
      closeMenu();
      memoDrawer.classList.remove('open');
      helpModal.hidden = true;
      return;
    }

    if (typing) return;

    /* 有限画板翻页 */
    if (currentBoard().mode === 'finite' && (e.key === 'PageUp' || e.key === 'PageDown')) {
      e.preventDefault();
      switchPage(currentBoard().activePage + (e.key === 'PageDown' ? 1 : -1));
      return;
    }

    /* 画笔快捷键 */
    if (e.key === 'p' || e.key === 'P') {
      e.preventDefault();
      if (brushState.active) exitBrushMode(); else enterBrushMode();
      return;
    }
    /* 套索快捷键 */
    if (e.key === 'l' || e.key === 'L') {
      e.preventDefault();
      if (lasso.active) exitLassoMode(); else enterLassoMode();
      return;
    }
    if (brushState.active) {
      if (e.key === 'b' || e.key === 'B') {
        setBrushTool('brush');
        e.preventDefault(); return;
      }
      if (e.key === 'e' || e.key === 'E') {
        setBrushTool('eraser');
        e.preventDefault(); return;
      }
      var isEraser = brushState.tool === 'eraser';
      var wMin = isEraser ? 4 : 1, wMax = isEraser ? 80 : 30;
      if (e.key === '[' && currentBrushWidth() > wMin) { setActiveBrushWidth(currentBrushWidth() - 1); e.preventDefault(); return; }
      if (e.key === ']' && currentBrushWidth() < wMax) { setActiveBrushWidth(currentBrushWidth() + 1); e.preventDefault(); return; }
    }

    var mod = e.metaKey || e.ctrlKey;

    if (mod && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) redo(); else undo();
      return;
    }

    if (mod && e.key.toLowerCase() === 'c') {
      if (selection) { e.preventDefault(); copySelected(); }
      return;
    }

    if (mod && e.key.toLowerCase() === 'v') {
      if (!elClipboard) return;
      /* 不在这里直接粘贴：先让原生 paste 事件判断系统剪贴板里是不是图片/外部文字，
         如果 paste 事件没触发，再回退到画板内部复制的元素 */
      pasteKeyAt = now();
      setTimeout(function () {
        if (lastPasteAt >= pasteKeyAt) return;
        if (elClipboard) pasteElement();
      }, 200);
      return;
    }

    if (mod && e.key.toLowerCase() === 'd') {
      if (lasso.active && (lasso.els.length || lasso.strokes.length)) {
        e.preventDefault();
        lassoDuplicate();
      } else if (selection) {
        e.preventDefault();
        duplicateSelected();
      }
      return;
    }

    if (e.key === 'Delete' || e.key === 'Backspace') {
      if (lasso.active && (lasso.els.length || lasso.strokes.length)) {
        e.preventDefault();
        lassoDelete();
        return;
      }
      if (selection) {
        e.preventDefault();
        removeSelected();
        return;
      }
    }

    /* 套索选中后方向键微调（元素 + 笔迹） */
    if (lasso.active && (lasso.els.length || lasso.strokes.length) &&
        ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].indexOf(e.key) >= 0) {
      e.preventDefault();
      var lstep = e.shiftKey ? 10 : 1;
      var ldx = e.key === 'ArrowLeft' ? -lstep : e.key === 'ArrowRight' ? lstep : 0;
      var ldy = e.key === 'ArrowUp' ? -lstep : e.key === 'ArrowDown' ? lstep : 0;
      if (now() - lastNudge > 500) { pushHistory(); lastNudge = now(); }
      var lb = currentBoard();
      lasso.els.forEach(function (id) {
        for (var i = 0; i < lb.elements.length; i++) {
          if (lb.elements[i].id === id) {
            lb.elements[i].x += ldx;
            lb.elements[i].y += ldy;
            syncNode(lb.elements[i]);
            break;
          }
        }
      });
      lasso.strokes.forEach(function (idx) {
        var st = lb.drawings[idx];
        if (!st) return;
        st.points.forEach(function (q) { q.x += ldx; q.y += ldy; });
      });
      lasso.path = lasso.path.map(function (q) { return { x: q.x + ldx, y: q.y + ldy }; });
      markDirty();
      drawPaint();
      return;
    }

    if (selection && ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].indexOf(e.key) >= 0) {
      e.preventDefault();
      var step = e.shiftKey ? 10 : 1;
      if (now() - lastNudge > 500) { pushHistory(); lastNudge = now(); }
      var el = selectedEl();
      if (!el) return;
      if (e.key === 'ArrowLeft') el.x -= step;
      if (e.key === 'ArrowRight') el.x += step;
      if (e.key === 'ArrowUp') el.y -= step;
      if (e.key === 'ArrowDown') el.y += step;
      syncNode(el);
      markDirty();
    }
  });

  window.addEventListener('keyup', function (e) {
    if (e.code === 'Space') {
      spaceHeld = false;
      stage.classList.remove('space');
    }
  });

  /* 切到后台 / 关闭标签页时立刻落盘一次，缩短「刚写完就刷新」的丢失窗口 */
  document.addEventListener('visibilitychange', function () {
    if (document.visibilityState !== 'hidden') return;
    saveMirrorNow();
    if (serverSync.loaded) serverFlush();
  });
  window.addEventListener('pagehide', function () { saveMirrorNow(); });

  /* ------------------------------ anchors ------------------------------ */

  var anchorBtn = document.getElementById('anchorBtn');
  var anchorPanel = document.getElementById('anchorPanel');
  var anchorList = document.getElementById('anchorList');
  var anchorCollapsed = {};

  function anchorRoot() {
    var b = currentBoard();
    if (!Array.isArray(b.anchors)) b.anchors = [];
    return b.anchors;
  }
  function walkAnchors(nodes, fn) {
    (nodes || []).forEach(function (n) { fn(n); if (n.children) walkAnchors(n.children, fn); });
  }
  function findAnchor(nodes, id) {
    for (var i = 0; i < (nodes || []).length; i++) {
      var n = nodes[i];
      if (n.id === id) return { node: n, list: nodes };
      if (n.children) { var r = findAnchor(n.children, id); if (r) return r; }
    }
    return null;
  }
  function countAnchorLeaves(nodes) {
    var c = 0;
    walkAnchors(nodes, function (n) { if (!n.children) c++; });
    return c;
  }
  function countAnchorGroups(nodes) {
    var c = 0;
    walkAnchors(nodes, function (n) { if (n.children) c++; });
    return c;
  }

  function closeAnchorPanel() { if (anchorPanel) anchorPanel.hidden = true; }
  function openAnchorPanel() {
    if (!anchorPanel) return;
    anchorPanel.hidden = false;
    renderAnchorPanel();
  }
  function toggleAnchorPanel() {
    if (!anchorPanel) return;
    if (anchorPanel.hidden) openAnchorPanel(); else closeAnchorPanel();
  }

  function jumpToAnchor(node) {
    var b = currentBoard();
    /* 有限页画板：先切到锚点所在的页，再回到页内位置 */
    if (b.mode === 'finite' && Array.isArray(b.pages) && b.pages.length) {
      var idx = -1;
      if (node.pageId) {
        for (var i = 0; i < b.pages.length; i++) {
          if (b.pages[i].id === node.pageId) { idx = i; break; }
        }
      }
      if (idx < 0 && typeof node.page === 'number') {
        idx = Math.min(Math.max(0, node.page | 0), b.pages.length - 1);
      }
      if (idx >= 0 && idx !== b.activePage) switchPage(idx);
      b = currentBoard();
    }
    var v = b.view;
    v.scale = Math.min(3, Math.max(0.2, Number(node.scale) || v.scale));
    v.x = stage.clientWidth / 2 - node.x * v.scale;
    v.y = stage.clientHeight / 2 - node.y * v.scale;
    applyView();
    markDirty();
  }

  /* 用当前视野造一个新锚点（有限页画板带上页码） */
  function makeAnchorNode() {
    var b = currentBoard();
    var center = centerOfViewport();
    var node = {
      id: uid(),
      name: '锚点 ' + (countAnchorLeaves(anchorRoot()) + 1),
      x: Math.round(center.x),
      y: Math.round(center.y),
      scale: b.view.scale
    };
    if (b.mode === 'finite' && Array.isArray(b.pages) && b.pages.length) {
      node.pageId = b.pages[b.activePage].id;
      node.page = b.activePage;
    }
    return node;
  }

  /* 加到某个分组里（或根目录末尾） */
  function addAnchorAtView(parentId) {
    var nodes = anchorRoot();
    var node = makeAnchorNode();
    if (parentId) {
      var found = findAnchor(nodes, parentId);
      if (!found) return;
      var parent = found.node;
      if (!Array.isArray(parent.children)) parent.children = [];
      parent.children.push(node);
      anchorCollapsed[parent.id] = false;
    } else {
      nodes.push(node);
    }
    pushHistory();
    markDirty();
    renderAnchorPanel();
    toast('已添加' + node.name);
  }

  /* 在某个锚点后面加一个同级锚点（不会把锚点变成文件夹） */
  function addAnchorSibling(node, list) {
    var fresh = makeAnchorNode();
    var idx = list.indexOf(node);
    if (idx < 0) list.push(fresh); else list.splice(idx + 1, 0, fresh);
    pushHistory();
    markDirty();
    renderAnchorPanel();
    toast('已添加' + fresh.name);
  }

  function addAnchorGroup(parentId) {
    var nodes = anchorRoot();
    var node = { id: uid(), name: '分组 ' + (countAnchorGroups(nodes) + 1), children: [] };
    if (parentId) {
      var found = findAnchor(nodes, parentId);
      if (!found) return;
      var parent = found.node;
      if (!Array.isArray(parent.children)) parent.children = [];
      parent.children.push(node);
      anchorCollapsed[parent.id] = false;
    } else {
      nodes.push(node);
    }
    anchorCollapsed[node.id] = false;
    pushHistory();
    markDirty();
    renderAnchorPanel();
    /* 新建后直接进入命名，避免出现一个不知名的文件夹 */
    var row = anchorList && anchorList.querySelector('.anchor-row[data-id="' + node.id + '"]');
    if (row) startAnchorRename(row, node);
  }

  function renderAnchorPanel() {
    if (!anchorPanel || anchorPanel.hidden || !anchorList) return;
    var b = currentBoard();
    var nodes = b.anchors || [];
    if (!nodes.length) {
      anchorList.innerHTML = '<div class="anchor-empty">' + (b.mode === 'finite'
        ? '还没有锚点。翻到某一页、调好位置后点「＋ 锚点」，以后一键回到这一页的这个位置。'
        : '还没有锚点。调好视野后点「＋ 锚点」，以后一键回到这里。') + '</div>';
      return;
    }
    /* 有限页画板：把锚点所在页显示成 P1 / P2 … */
    function pageLabel(n) {
      if (b.mode !== 'finite' || !Array.isArray(b.pages)) return '';
      var idx = -1;
      if (n.pageId) {
        for (var i = 0; i < b.pages.length; i++) if (b.pages[i].id === n.pageId) { idx = i; break; }
      }
      if (idx < 0 && typeof n.page === 'number') idx = Math.min(Math.max(0, n.page | 0), b.pages.length - 1);
      return idx >= 0 ? '<span class="anc-page">P' + (idx + 1) + '</span>' : '';
    }
    var html = '';
    (function build(list, depth) {
      list.forEach(function (n) {
        var isGroup = Array.isArray(n.children);
        html += '<div class="anchor-row ' + (isGroup ? 'group' : 'leaf') + '" data-id="' + n.id + '" draggable="true" style="padding-left:' + (4 + depth * 14) + 'px">';
        html += isGroup
          ? '<button class="anc-caret" data-act="toggle">' + (anchorCollapsed[n.id] ? '▸' : '▾') + '</button><span class="anc-icon">📁</span>'
          : '<span class="anc-caret"></span><span class="anc-icon">📍</span>';
        html += '<span class="anc-name" data-act="' + (isGroup ? 'toggle' : 'jump') + '" title="' + esc(n.name) + '">' + esc(n.name) + '</span>';
        html += pageLabel(n);
        html += '<span class="anc-acts">' +
          '<button data-act="add" title="' + (isGroup ? '在这个分组里添加锚点' : '在它后面添加同级锚点') + '">＋</button>' +
          (isGroup ? '<button data-act="addgroup" title="在分组里新建子分组">📁＋</button>' : '') +
          '<button data-act="rename" title="重命名">✎</button>' +
          '<button data-act="del" title="删除">🗑</button>' +
          '</span>';
        html += '</div>';
        if (isGroup && !anchorCollapsed[n.id]) build(n.children, depth + 1);
      });
    })(nodes, 0);
    anchorList.innerHTML = html;
  }

  function startAnchorRename(row, node) {
    var nameEl = row.querySelector('.anc-name');
    if (!nameEl) return;
    var input = document.createElement('input');
    input.className = 'anc-rename';
    input.value = node.name;
    nameEl.replaceWith(input);
    input.focus();
    input.select();
    function done(ok) {
      var v = input.value.trim();
      if (ok && v && v !== node.name) {
        node.name = v;
        pushHistory();
        markDirty();
      }
      renderAnchorPanel();
    }
    input.addEventListener('keydown', function (e) {
      if (e.key === 'Enter') { e.preventDefault(); done(true); }
      else if (e.key === 'Escape') { e.preventDefault(); done(false); }
    });
    input.addEventListener('blur', function () { done(true); });
    input.addEventListener('click', function (e) { e.stopPropagation(); });
  }

  function removeAnchorNode(node, list) {
    var isGroup = Array.isArray(node.children);
    var leaves = 0;
    walkAnchors([node], function (n) { if (!n.children) leaves++; });
    var msg = isGroup
      ? '删除分组「' + node.name + '」及其中 ' + leaves + ' 个锚点？'
      : '删除锚点「' + node.name + '」？';
    if (!confirm(msg)) return;
    var idx = list.indexOf(node);
    if (idx < 0) return;
    pushHistory();
    list.splice(idx, 1);
    markDirty();
    renderAnchorPanel();
  }

  /* 拖动锚点：拖到分组上放进去，拖到锚点上放到它后面，拖到空白处移到根目录 */
  function moveAnchorTo(dragId, targetId) {
    var from = findAnchor(anchorRoot(), dragId);
    if (!from) return;
    var node = from.node;
    if (dragId === targetId) return;
    var target = targetId ? findAnchor(anchorRoot(), targetId) : null;
    if (target && (target.node === node || (node.children && findAnchor(node.children, targetId)))) return;
    pushHistory();
    var idx = from.list.indexOf(node);
    if (idx < 0) return;
    from.list.splice(idx, 1);
    if (!target) {
      anchorRoot().push(node);
    } else if (Array.isArray(target.node.children)) {
      target.node.children.push(node);
      anchorCollapsed[target.node.id] = false;
    } else {
      var ti = target.list.indexOf(target.node);
      target.list.splice(ti + 1, 0, node);
    }
    markDirty();
    renderAnchorPanel();
    toast('已移动「' + node.name + '」');
  }

  if (anchorList) {
    anchorList.addEventListener('click', function (e) {
      var row = e.target.closest('.anchor-row');
      if (!row) return;
      var found = findAnchor(anchorRoot(), row.dataset.id);
      if (!found) return;
      var node = found.node;
      var isGroup = Array.isArray(node.children);
      var actEl = e.target.closest('[data-act]');
      var act = actEl ? actEl.dataset.act : '';
      if (act === 'toggle') {
        anchorCollapsed[node.id] = !anchorCollapsed[node.id];
        renderAnchorPanel();
      } else if (act === 'jump') {
        if (!isGroup) jumpToAnchor(node);
      } else if (act === 'add') {
        if (isGroup) addAnchorAtView(node.id);
        else addAnchorSibling(node, found.list);
      } else if (act === 'addgroup') {
        addAnchorGroup(node.id);
      } else if (act === 'rename') {
        startAnchorRename(row, node);
      } else if (act === 'del') {
        removeAnchorNode(node, found.list);
      }
    });

    var dragAnchorId = null;
    anchorList.addEventListener('dragstart', function (e) {
      if (e.target.closest('input')) { e.preventDefault(); return; }
      var row = e.target.closest('.anchor-row');
      if (!row) return;
      dragAnchorId = row.dataset.id;
      e.dataTransfer.setData('text/panel-anchor', dragAnchorId);
      e.dataTransfer.effectAllowed = 'move';
      row.classList.add('dragging');
    });
    anchorList.addEventListener('dragend', function (e) {
      var row = e.target.closest('.anchor-row');
      if (row) row.classList.remove('dragging');
      Array.prototype.forEach.call(anchorList.querySelectorAll('.drop-into'), function (n) { n.classList.remove('drop-into'); });
      dragAnchorId = null;
    });
    anchorList.addEventListener('dragover', function (e) {
      var dt = e.dataTransfer;
      if (!dt || Array.prototype.indexOf.call(dt.types || [], 'text/panel-anchor') < 0) return;
      e.preventDefault();
      dt.dropEffect = 'move';
      Array.prototype.forEach.call(anchorList.querySelectorAll('.drop-into'), function (n) { n.classList.remove('drop-into'); });
      var row = e.target.closest('.anchor-row');
      if (row) row.classList.add('drop-into');
    });
    anchorList.addEventListener('dragleave', function (e) {
      if (!anchorList.contains(e.relatedTarget)) {
        Array.prototype.forEach.call(anchorList.querySelectorAll('.drop-into'), function (n) { n.classList.remove('drop-into'); });
      }
    });
    anchorList.addEventListener('drop', function (e) {
      var id = dragAnchorId || (e.dataTransfer && e.dataTransfer.getData('text/panel-anchor'));
      if (!id) return;
      e.preventDefault();
      var row = e.target.closest('.anchor-row');
      Array.prototype.forEach.call(anchorList.querySelectorAll('.drop-into'), function (n) { n.classList.remove('drop-into'); });
      moveAnchorTo(id, row ? row.dataset.id : null);
    });
  }
  if (anchorBtn) anchorBtn.addEventListener('click', toggleAnchorPanel);
  if (anchorPanel) {
    document.getElementById('anchorAdd').addEventListener('click', function () { addAnchorAtView(null); });
    document.getElementById('anchorGroup').addEventListener('click', function () { addAnchorGroup(null); });
    document.getElementById('anchorClose').addEventListener('click', closeAnchorPanel);
  }

  /* ---------------------- 跳转锚点按钮（跨画板） ---------------------- */

  var jumpPicker = $('#jumpPicker');
  var jumpList = $('#jumpList');
  var jumpSearch = $('#jumpSearch');

  function closeJumpPicker() { if (jumpPicker) jumpPicker.hidden = true; }

  /* 收集所有画板里的叶子锚点（分组不是锚点） */
  function collectAnchorLeaves() {
    var out = [];
    state.boards.forEach(function (b) {
      (function walk(list, depth) {
        (list || []).forEach(function (n) {
          if (Array.isArray(n.children)) walk(n.children, depth + 1);
          else out.push({ board: b, node: n, depth: depth });
        });
      })(b.anchors || [], 0);
    });
    return out;
  }

  function renderJumpPicker() {
    if (!jumpList) return;
    var q = (jumpSearch && jumpSearch.value || '').trim().toLowerCase();
    var all = collectAnchorLeaves();
    var html = '';
    var lastBoard = null;
    var shown = 0;
    all.forEach(function (it) {
      var title = (it.node.name || '') + ' ' + (it.board.name || '');
      if (q && title.toLowerCase().indexOf(q) < 0) return;
      if (it.board.id !== lastBoard) {
        html += '<div class="jump-board">' + esc(it.board.name) + (it.board.mode === 'infinite' ? ' · 无限' : ' · 有限') + '</div>';
        lastBoard = it.board.id;
      }
      var page = '';
      if (it.board.mode === 'finite' && Array.isArray(it.board.pages) && it.node.pageId) {
        for (var i = 0; i < it.board.pages.length; i++) {
          if (it.board.pages[i].id === it.node.pageId) { page = 'P' + (i + 1); break; }
        }
      }
      html += '<button class="jump-item" data-bid="' + it.board.id + '" data-aid="' + it.node.id + '" style="padding-left:' + (10 + it.depth * 12) + 'px">' +
        '<span class="jump-dot">📍</span>' + esc(it.node.name || '锚点') + (page ? '<em class="jump-page">' + page + '</em>' : '') + '</button>';
      shown++;
    });
    jumpList.innerHTML = html || '<div class="anchor-empty">还没有锚点。先到目标位置打开「锚点」→「＋ 锚点」。</div>';
  }

  function openJumpPicker() {
    if (!jumpPicker) return;
    closeAnchorPanel();
    jumpPicker.hidden = false;
    if (jumpSearch) { jumpSearch.value = ''; }
    renderJumpPicker();
    if (jumpSearch) jumpSearch.focus();
  }

  /* 跳到指定画板里的锚点（会自动切换画板/翻页） */
  function openAnchorTarget(boardId, anchorId) {
    var b = null;
    for (var i = 0; i < state.boards.length; i++) if (state.boards[i].id === boardId) b = state.boards[i];
    if (!b) { toast('目标画板已不存在'); return; }
    var found = findAnchor(b.anchors || [], anchorId);
    if (!found || Array.isArray(found.node.children)) { toast('目标锚点已不存在'); return; }
    if (state.activeBoardId !== b.id) switchBoard(b.id);
    jumpToAnchor(found.node);
    toast('已跳转：' + found.node.name);
  }

  /* 在当前视野放一个跳转按钮 */
  function createJumpButton(boardId, anchorId) {
    var b = null;
    for (var i = 0; i < state.boards.length; i++) if (state.boards[i].id === boardId) b = state.boards[i];
    if (!b) return;
    var found = findAnchor(b.anchors || [], anchorId);
    if (!found || Array.isArray(found.node.children)) return;
    /* 已选中一个跳转按钮时，「改目标」直接改它 */
    var cur = selectedEl();
    if (cur && cur.type === 'anchorlink') {
      pushHistory();
      cur.targetBoardId = b.id;
      cur.targetAnchorId = found.node.id;
      cur.text = '↗ ' + (found.node.name || '锚点');
      syncNode(cur);
      markDirty();
      renderSelbar();
      closeJumpPicker();
      toast('已改为跳转：' + found.node.name);
      return;
    }
    var scale = currentBoard().view.scale || 1;
    var c = centerOfViewport();
    var w = Math.round(170 / scale);
    var h = Math.round(38 / scale);
    var el = {
      id: uid(),
      type: 'anchorlink',
      x: Math.round(c.x - w / 2),
      y: Math.round(c.y - h / 2),
      w: w,
      h: h,
      text: '↗ ' + (found.node.name || '锚点'),
      fontSize: Math.max(9, Math.round(14 / scale)),
      color: '#2b6cb0',
      bold: true,
      italic: false,
      align: 'center',
      targetBoardId: b.id,
      targetAnchorId: found.node.id
    };
    pushHistory();
    currentBoard().elements.push(el);
    renderCanvas();
    select(el.id);
    markDirty();
    closeJumpPicker();
    toast('已添加跳转按钮：' + found.node.name);
  }

  if (jumpList) {
    jumpList.addEventListener('click', function (e) {
      var item = e.target.closest('.jump-item');
      if (!item) return;
      createJumpButton(item.dataset.bid, item.dataset.aid);
    });
  }
  if (jumpSearch) jumpSearch.addEventListener('input', renderJumpPicker);
  var anchorLinkBtn = $('#anchorLinkBtn');
  if (anchorLinkBtn) anchorLinkBtn.addEventListener('click', function () {
    if (jumpPicker && !jumpPicker.hidden) closeJumpPicker();
    else openJumpPicker();
  });
  if (jumpPicker) {
    document.getElementById('jumpClose').addEventListener('click', closeJumpPicker);
  }

  /* ------------------------------ init ------------------------------ */

  state = load();

  /* 画笔图层初始化：必须在首次 renderAll 之前，
     否则页面加载时磁盘上的笔迹不会显示 */
  paintCanvas = document.getElementById('paintCanvas');
  paintCtx = paintCanvas.getContext('2d');
  paintCanvas.style.pointerEvents = 'none';

  lassoBar = $('#lassobar');
  lsCount = $('#lsCount');
  bindPaintCanvasEvents();

  renderAll();
  resizePaintCanvas();
  drawPaint();

  /* 仓库目录里的存档优先于浏览器本地缓存 */
  serverBoot();

  if (!state.memos.length && state.boards.length === 1 && !state.boards[0].elements.length) {
    // 保持空画板干净
  }
})();
