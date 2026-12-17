/* ============================================================
   3D 实验室 · 零依赖 Canvas 2D 渲染器
   A. 训练工厂（读 / 学 / 练 / 教 + token 传送带）
   B. KV 内存墙（V4.1 / V4-Flash / V1 对数塔高）
   无 module、无外部依赖、无网络请求，file:// 可跑。
   ============================================================ */
(function () {
  'use strict';

  var section = document.getElementById('lab3d');
  var canvas = document.getElementById('lab3d-canvas');
  if (!section || !canvas) return;

  var $ = function (sel, root) { return (root || document).querySelector(sel); };
  var $$ = function (sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); };

  var params = new URLSearchParams(window.location.search);
  var isTest = params.get('selftest') === '3d';
  var isShot = !isTest && params.get('shot') === '3d';
  var forceNoCanvas = params.get('nocanvas') === '1';

  var TAU = Math.PI * 2;
  var clamp = function (v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; };
  var nowMs = function () {
    return (window.performance && window.performance.now) ? window.performance.now() : Date.now();
  };

  /* ---------- 向量 ---------- */

  function sub(a, b) { return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z }; }
  function dot(a, b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
  function cross(a, b) {
    return {
      x: a.y * b.z - a.z * b.y,
      y: a.z * b.x - a.x * b.z,
      z: a.x * b.y - a.y * b.x
    };
  }
  function norm(a) {
    var l = Math.sqrt(dot(a, a)) || 1;
    return { x: a.x / l, y: a.y / l, z: a.z / l };
  }

  var LIGHT = norm({ x: -0.45, y: 0.9, z: 0.55 });

  /* ---------- 数据 ---------- */

  var STATIONS = [
    { id: 'read', num: '01', char: '读', sub: '预训练', x: -5.4 },
    { id: 'sft', num: '02', char: '学', sub: 'SFT', x: -1.8 },
    { id: 'rl', num: '03', char: '练', sub: 'RL', x: 1.8 },
    { id: 'opd', num: '04', char: '教', sub: 'OPD', x: 5.4 }
  ];
  var PLATFORM_Z = -1.6;
  var PLATFORM_Y = 0.475;
  var PLATFORM_TOP = 0.95;

  var STATION_DATA = {
    read: {
      num: '01', char: '读',
      kicker: '工位 01 / 预训练',
      title: '读：把 45T token 读一遍',
      body: '模型先读 45 万亿个多模态 token，只练一件事：给定前文，猜下一个 token。语言、常识、代码、世界知识在这一步进来。',
      points: [
        '45T 多模态 token，文本 : 多模态 = 7 : 1',
        '64K 序列起步，34T token 时扩到 1M',
        'batch 100.6M token，Muon + AdamW'
      ],
      source: '来源：V4.1 技术报告 §3；research-report.md 第 98–105 行。'
    },
    sft: {
      num: '02', char: '学',
      kicker: '工位 02 / SFT',
      title: '学：看标准答案',
      body: '老师写标准答案，模型照着模仿。这一步教它听懂指令、按格式回答、先思考再给结论。它决定“像不像助手”，不决定“做不做对”。',
      points: [
        '高质量指令—回答对',
        '格式、角色、拒答边界在这里定型',
        '报告没有披露 SFT 数据量'
      ],
      source: '来源：V4.1 技术报告 §4.1；research-report.md 第 116–124 行。'
    },
    rl: {
      num: '03', char: '练',
      kicker: '工位 03 / RL',
      title: '练：自己做题，按结果调概率',
      body: '同一道题采样一组答案，组内互相比。比平均好的加分，比平均差的减分。这套方法叫 GRPO，省掉了单独的裁判模型。',
      points: [
        '异步 GRPO；可验证奖励',
        '长度惩罚 + 推理努力度 b ∈ 1..100',
        '跨 scaffold 联合训练；DSec 百万沙箱'
      ],
      source: '来源：V4.1 技术报告 §4.3–4.4；research-report.md 第 138–155 行。'
    },
    opd: {
      num: '04', char: '教',
      kicker: '工位 04 / OPD',
      title: '教：老师沿着学生的思路补课',
      body: '学生先自己生成轨迹，40+ teacher 在学生自己的轨迹上给 token 级分布，学生只学自己会走的路。',
      points: [
        '40+ teacher 模型',
        '全词表 on-policy distillation',
        '后训练最后一步，异步生成'
      ],
      source: '来源：V4.1 技术报告 §4.5；research-report.md 第 157–163 行。'
    }
  };

  var KV_MODELS = [
    { id: 'v41', name: 'V4.1-Flash', bpt: 890, label: '890 B/token', color: '#2B4BFF', x: -4.4 },
    { id: 'v4flash', name: 'V4-Flash', bpt: 3560, label: '3.56 KB/token', color: '#A9B6D6', x: 0 },
    { id: 'v1', name: 'V1', bpt: 389000, label: '389 KB/token', color: '#FF6A2B', x: 4.4 }
  ];
  var CTX = [
    { tokens: 64000, label: '64K' },
    { tokens: 128000, label: '128K' },
    { tokens: 256000, label: '256K' },
    { tokens: 512000, label: '512K' },
    { tokens: 1000000, label: '1M' }
  ];
  var CONC = [
    { n: 1, label: '1' },
    { n: 8, label: '8' },
    { n: 32, label: '32' },
    { n: 64, label: '64' },
    { n: 128, label: '128' }
  ];
  var WALL_GB = 80;
  var LOG_MIN = -2, LOG_MAX = 5, TOWER_Y0 = 0.35, TOWER_Y1 = 8.4;

  var TOWER_DATA = {
    v41: {
      kicker: 'B / 第 3 代 / FP4 主 KV',
      title: 'V4.1-Flash：890 B/token',
      body: 'FP4 主 KV + CED + CSA2。每 token 890 B，1M 单序列约 0.89 GB，64 并发约 57 GB。',
      points: [
        '890 B/token，约为 V4-Flash 的 1/4、V1 的 1/437',
        'FP4（E2M1），每 16 通道一个 E4M3 scale',
        'prefill 8B / decode 16B 激活'
      ],
      source: '来源：V4.1 技术报告 §2；research-report.md 第 77–89 行。'
    },
    v4flash: {
      kicker: 'B / 第 2 代 / V4 小模型线',
      title: 'V4-Flash：3.56 KB/token',
      body: '284B 总参数、13B 激活。1M 单序列约 3.56 GB，64 并发约 228 GB；相对 V1，KV 约为 1/109。',
      points: [
        '2026-04 发布，V4 的小模型线',
        '每 token 约 3.56 KB',
        '同样 1M 上下文，KV 是 V4.1 的约 4 倍'
      ],
      source: '来源：research-report.md 版本表与效率账本。'
    },
    v1: {
      kicker: 'B / 第 1 代 / 量级示意',
      title: 'V1：389 KB/token',
      body: '每 token 约 389 KB，1M 单序列约 389 GB，64 并发约 24.9 TB。这是量级示意，不是精确复现。',
      points: [
        '相对 V4.1 约 437 倍',
        '只算主 KV，不含激活与框架开销',
        '1M × 64 需要约 312 张 80GB 卡'
      ],
      source: '来源：research-report.md 第 82–89 行；V1 数值为量级示意。'
    }
  };

  /* ---------- 状态 ---------- */

  var state = {
    scene: 'factory',
    running: true,
    speed: 5,
    ctxIndex: 4,
    concIndex: 3,
    selected: { factory: 'read', kv: 'v41' },
    cameras: {
      factory: { yaw: -0.58, pitch: 0.38, zoom: 1.00, base: 20, fov: 42, target: { x: 0, y: 1.2, z: 0 }, userChanged: false },
      kv: { yaw: -0.60, pitch: 0.20, zoom: 0.95, base: 19.5, fov: 40, target: { x: 0, y: 3.6, z: 0 }, userChanged: false }
    },
    t: 0,
    spawnAcc: 0,
    particleSeq: 0,
    particles: [],
    heights: { v41: 4.669, v4flash: 5.361, v1: 7.704 },
    gb: { v41: 56.96, v4flash: 227.84, v1: 24896 },
    reduced: false,
    visible: true,
    renderer: 'fallback',
    w: 0, h: 0, dpr: 1,
    narrow: false,
    hover: null,
    flash: { read: -9, sft: -9, rl: -9, opd: -9 },
    stats: { draws: 0, frames: 0 },
    lastProjector: null,
    testFailed: false,
    failReason: ''
  };

  if (isShot) {
    state.cameras.factory.zoom = 1.08;
    state.cameras.kv.zoom = 1.05;
  }

  /* ---------- DOM ---------- */

  var els = {
    stage: $('#lab3d-stage'),
    overlay: $('#lab3d-overlay'),
    status: $('#lab3d-status'),
    camhint: $('#lab3d-camhint'),
    reset: $('#lab3d-reset-view'),
    caption: $('#lab3d-caption'),
    panelFactory: $('#lab3d-panel-factory'),
    panelKv: $('#lab3d-panel-kv'),
    run: $('#lab3d-run'),
    runLabel: $('#lab3d-run-label'),
    speed: $('#lab3d-speed'),
    speedOut: $('#lab3d-speed-out'),
    ctx: $('#lab3d-ctx'),
    ctxOut: $('#lab3d-ctx-out'),
    conc: $('#lab3d-conc'),
    concOut: $('#lab3d-conc-out'),
    detailKicker: $('#lab3d-detail-kicker'),
    detailTitle: $('#lab3d-detail-title'),
    detailBody: $('#lab3d-detail-body'),
    detailPoints: $('#lab3d-detail-points'),
    detailSrc: $('#lab3d-detail-src'),
    selftest: $('#lab3d-selftest'),
    selftestResult: $('#lab3d-selftest-result'),
    selftestLog: $('#lab3d-selftest-log')
  };

  var g2d = null;
  var pickTargets = [];
  var pointers = new Map();
  var drag = null;
  var pinch = null;
  var suppress = false;
  var raf = 0;
  var lastFrame = 0;
  var io = null;
  var ro = null;
  var mq = null;
  var testTimer = 0;
  var checks = [];

  /* ---------- 格式化 ---------- */

  function fmtGB(gb) {
    if (!isFinite(gb) || gb <= 0) return '0';
    if (gb >= 1000) return (gb / 1000).toFixed(1) + ' TB';
    if (gb >= 100) return Math.round(gb) + ' GB';
    if (gb >= 1) return gb.toFixed(1) + ' GB';
    return Math.round(gb * 1000) + ' MB';
  }

  function towerY(gb) {
    return TOWER_Y0 + (Math.log10(Math.max(gb, 1e-9)) - LOG_MIN) / (LOG_MAX - LOG_MIN) * (TOWER_Y1 - TOWER_Y0);
  }

  function expectedGB(id, ctxIndex, concIndex) {
    var m = null;
    for (var i = 0; i < KV_MODELS.length; i += 1) if (KV_MODELS[i].id === id) m = KV_MODELS[i];
    if (!m) return 0;
    var ci = clamp(Math.round(ctxIndex), 0, CTX.length - 1);
    var ni = clamp(Math.round(concIndex), 0, CONC.length - 1);
    return m.bpt * CTX[ci].tokens * CONC[ni].n / 1e9;
  }

  /* ---------- 相机与投影 ---------- */

  function makeProjector(cam, W, H) {
    var cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    var cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    var dist = cam.base / cam.zoom;
    var eye = {
      x: cam.target.x + dist * cp * sy,
      y: cam.target.y + dist * sp,
      z: cam.target.z + dist * cp * cy
    };
    var f = norm(sub(cam.target, eye));
    var r = norm(cross(f, { x: 0, y: 1, z: 0 }));
    var u = cross(r, f);
    var focal = (H / 2) / Math.tan((cam.fov * Math.PI / 180) / 2);
    return {
      eye: eye,
      f: f,
      r: r,
      u: u,
      focal: focal,
      W: W,
      H: H,
      project: function (p) {
        var v = sub(p, eye);
        var z = dot(v, f);
        if (z <= 0.15) return null;
        return {
          x: W / 2 + dot(v, r) * focal / z,
          y: H / 2 - dot(v, u) * focal / z,
          z: z
        };
      }
    };
  }

  function wrapAngle(a) {
    return ((a + Math.PI) % TAU + TAU) % TAU - Math.PI;
  }

  /* ---------- 颜色 ---------- */

  function hexToRgb(hex) {
    var h = String(hex).replace('#', '');
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    var n = parseInt(h, 16);
    return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255 };
  }

  function shade(hex, f) {
    var c = hexToRgb(hex);
    return 'rgb(' + Math.round(clamp(c.r * f, 0, 255)) + ',' + Math.round(clamp(c.g * f, 0, 255)) + ',' + Math.round(clamp(c.b * f, 0, 255)) + ')';
  }

  /* ---------- 绘制项 ---------- */

  var FACE_DEFS = [
    { idx: [4, 5, 6, 7], n: [0, 0, 1] },
    { idx: [0, 3, 2, 1], n: [0, 0, -1] },
    { idx: [1, 2, 6, 5], n: [1, 0, 0] },
    { idx: [0, 4, 7, 3], n: [-1, 0, 0] },
    { idx: [3, 7, 6, 2], n: [0, 1, 0], top: true },
    { idx: [0, 1, 5, 4], n: [0, -1, 0] }
  ];

  function boxCorners(b) {
    var hw = b.w / 2, hh = b.h / 2, hd = b.d / 2;
    var rot = b.rot || 0, c = Math.cos(rot), s = Math.sin(rot);
    var signs = [
      [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
    ];
    var pts = [];
    for (var i = 0; i < signs.length; i += 1) {
      var lx = signs[i][0] * hw, ly = signs[i][1] * hh, lz = signs[i][2] * hd;
      pts.push({
        x: b.x + lx * c + lz * s,
        y: b.y + ly,
        z: b.z - lx * s + lz * c
      });
    }
    return pts;
  }

  function addBox(items, proj, b, opts) {
    opts = opts || {};
    var pts = boxCorners(b);
    var rot = b.rot || 0, c = Math.cos(rot), s = Math.sin(rot);

    if (opts.shadow !== false && b.h > 0.25 && b.w > 0.5) {
      var base = proj.project({ x: b.x, y: b.y - b.h / 2 + 0.01, z: b.z });
      if (base) {
        var rad = clamp(b.w * proj.focal / Math.max(base.z, 0.1) * 1.25, 14, 220);
        (function (q, r) {
          items.push({
            depth: q.z + 0.35,
            order: (opts.order || 0) - 0.6,
            draw: function (g) {
              g.save();
              g.translate(q.x, q.y);
              g.scale(1, 0.3);
              var rg = g.createRadialGradient(0, 0, 0, 0, 0, r);
              rg.addColorStop(0, 'rgba(0,0,0,.48)');
              rg.addColorStop(0.55, 'rgba(0,0,0,.20)');
              rg.addColorStop(1, 'rgba(0,0,0,0)');
              g.fillStyle = rg;
              g.beginPath();
              g.arc(0, 0, r, 0, TAU);
              g.fill();
              g.restore();
            }
          });
        })(base, rad);
      }
    }

    for (var fi = 0; fi < FACE_DEFS.length; fi += 1) {
      var face = FACE_DEFS[fi];
      var p0 = pts[face.idx[0]], p1 = pts[face.idx[1]], p2 = pts[face.idx[2]], p3 = pts[face.idx[3]];
      var cx = (p0.x + p1.x + p2.x + p3.x) / 4;
      var cy = (p0.y + p1.y + p2.y + p3.y) / 4;
      var cz = (p0.z + p1.z + p2.z + p3.z) / 4;
      var n = {
        x: face.n[0] * c + face.n[2] * s,
        y: face.n[1],
        z: -face.n[0] * s + face.n[2] * c
      };
      var toEye = { x: proj.eye.x - cx, y: proj.eye.y - cy, z: proj.eye.z - cz };
      if (dot(n, toEye) <= 0.0001) continue;
      var a = proj.project(p0), bq = proj.project(p1), cq = proj.project(p2), dq = proj.project(p3);
      if (!a || !bq || !cq || !dq) continue;
      var depth = (a.z + bq.z + cq.z + dq.z) / 4;
      var baseColor = opts.color || b.color || '#fffdf8';
      var topBase = opts.topColor || b.topColor;
      if (face.top && topBase) baseColor = topBase;
      var lit = 0.72 + 0.28 * Math.max(0, dot(n, LIGHT));
      var stroke = opts.stroke === null ? null : (face.top && opts.topStroke ? opts.topStroke : (opts.stroke || 'rgba(155,185,255,.28)'));
      var lineWidth = opts.lineWidth || 1;
      var alpha = opts.alpha;
      var glow = opts.glow;
      var glowBlur = opts.glowBlur || 14;
      (function (a2, b2, c2, d2, col, strokeColor, lw, dep, al, gl, blur, isTop, litVal) {
        items.push({
          depth: dep,
          order: opts.order || 0,
          draw: function (g) {
            g.save();
            if (al != null) g.globalAlpha = al;
            var grad = g.createLinearGradient(a2.x, a2.y, d2.x, d2.y);
            grad.addColorStop(0, shade(col, Math.min(1.25, litVal * 1.12)));
            grad.addColorStop(0.58, shade(col, litVal));
            grad.addColorStop(1, shade(col, litVal * 0.66));
            g.beginPath();
            g.moveTo(a2.x, a2.y);
            g.lineTo(b2.x, b2.y);
            g.lineTo(c2.x, c2.y);
            g.lineTo(d2.x, d2.y);
            g.closePath();
            g.fillStyle = grad;
            g.fill();
            if (strokeColor) {
              if (gl) { g.shadowColor = gl; g.shadowBlur = blur; }
              g.strokeStyle = strokeColor;
              g.lineWidth = lw;
              g.stroke();
              g.shadowBlur = 0;
            }
            if (isTop) {
              g.beginPath();
              g.moveTo(a2.x, a2.y);
              g.lineTo(b2.x, b2.y);
              g.strokeStyle = 'rgba(255,255,255,.34)';
              g.lineWidth = 1;
              g.stroke();
            }
            g.restore();
          }
        });
      })(a, bq, cq, dq, baseColor, stroke, lineWidth, depth, alpha, glow, glowBlur, !!face.top, lit);
    }
  }

  function addLine(items, proj, a3, b3, opts) {
    opts = opts || {};
    var a = proj.project(a3), b = proj.project(b3);
    if (!a || !b) return;
    var depth = (a.z + b.z) / 2 - (opts.bias || 0);
    var color = opts.color || 'rgba(20,22,27,.8)';
    var width = opts.width || 1;
    var dash = opts.dash || null;
    var glow = opts.glow || null;
    var glowBlur = opts.glowBlur || 10;
    (function (aa, bb, col, lw, ds, gl, blur) {
      items.push({
        depth: depth,
        order: opts.order || 0,
        draw: function (g) {
          g.save();
          if (gl) { g.shadowColor = gl; g.shadowBlur = blur; }
          g.beginPath();
          g.moveTo(aa.x, aa.y);
          g.lineTo(bb.x, bb.y);
          g.strokeStyle = col;
          g.lineWidth = lw;
          if (ds) g.setLineDash(ds);
          g.stroke();
          if (ds) g.setLineDash([]);
          g.restore();
        }
      });
    })(a, b, color, width, dash, glow, glowBlur);
  }

  function addLoop(items, proj, pts3, opts) {
    opts = opts || {};
    var qs = [];
    for (var i = 0; i < pts3.length; i += 1) {
      var q = proj.project(pts3[i]);
      if (!q) return;
      qs.push(q);
    }
    var depth = 0;
    for (var j = 0; j < qs.length; j += 1) depth += qs[j].z;
    depth = depth / qs.length - (opts.bias || 0);
    var color = opts.color || 'rgba(20,22,27,.8)';
    var width = opts.width || 1;
    var glow = opts.glow || null;
    var glowBlur = opts.glowBlur || 12;
    items.push({
      depth: depth,
      order: opts.order || 0,
      draw: function (g) {
        g.save();
        if (glow) { g.shadowColor = glow; g.shadowBlur = glowBlur; }
        g.beginPath();
        g.moveTo(qs[0].x, qs[0].y);
        for (var k = 1; k < qs.length; k += 1) g.lineTo(qs[k].x, qs[k].y);
        g.closePath();
        g.strokeStyle = color;
        g.lineWidth = width;
        g.stroke();
        g.restore();
      }
    });
  }

  function addText(items, proj, p3, text, opts) {
    opts = opts || {};
    var q = proj.project(p3);
    if (!q) return;
    items.push({
      depth: q.z - (opts.bias || 0.02),
      order: opts.order || 0,
      draw: function (g) {
        g.font = opts.font || '9px "Cascadia Code", Consolas, monospace';
        g.fillStyle = opts.color || '#6b6f7a';
        g.textAlign = opts.align || 'left';
        g.textBaseline = opts.baseline || 'alphabetic';
        g.fillText(text, q.x, q.y);
      }
    });
  }

  function addPickBox(kind, id, b) {
    var pts = boxCorners(b);
    var zs = 0;
    for (var i = 0; i < pts.length; i += 1) {
      var q = state.lastProjector.project(pts[i]);
      if (!q) return;
      pts[i] = q;
      zs += q.z;
    }
    var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (var j = 0; j < pts.length; j += 1) {
      minX = Math.min(minX, pts[j].x);
      maxX = Math.max(maxX, pts[j].x);
      minY = Math.min(minY, pts[j].y);
      maxY = Math.max(maxY, pts[j].y);
    }
    pickTargets.push({
      kind: kind, id: id,
      x0: minX, y0: minY, x1: maxX, y1: maxY,
      depth: zs / pts.length
    });
  }

  /* ---------- 画布背景、地面、墙 ---------- */

  function drawAmbient(W, H) {
    var bg = g2d.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, '#070b16');
    bg.addColorStop(0.52, '#0b1226');
    bg.addColorStop(1, '#05070d');
    g2d.fillStyle = bg;
    g2d.fillRect(0, 0, W, H);

    var glow = g2d.createRadialGradient(W * 0.5, H * 0.43, 8, W * 0.5, H * 0.43, Math.max(W, H) * 0.78);
    glow.addColorStop(0, 'rgba(43,75,255,.22)');
    glow.addColorStop(0.42, 'rgba(43,75,255,.07)');
    glow.addColorStop(1, 'rgba(0,0,0,0)');
    g2d.fillStyle = glow;
    g2d.fillRect(0, 0, W, H);

    var horizon = g2d.createLinearGradient(0, H * 0.34, 0, H * 0.58);
    horizon.addColorStop(0, 'rgba(43,75,255,0)');
    horizon.addColorStop(0.5, 'rgba(43,75,255,.06)');
    horizon.addColorStop(1, 'rgba(43,75,255,0)');
    g2d.fillStyle = horizon;
    g2d.fillRect(0, H * 0.34, W, H * 0.24);

    var rnd = mulberry32(19);
    g2d.save();
    for (var i = 0; i < 84; i += 1) {
      var x = rnd() * W;
      var y = rnd() * H * 0.66;
      var r = 0.5 + rnd() * 1.1;
      var a = 0.04 + rnd() * 0.16;
      g2d.beginPath();
      g2d.arc(x, y, r, 0, TAU);
      g2d.fillStyle = 'rgba(190,210,255,' + a.toFixed(3) + ')';
      g2d.fill();
    }
    g2d.restore();
  }

  function drawVignette(W, H) {
    var v = g2d.createRadialGradient(W * 0.5, H * 0.48, Math.min(W, H) * 0.24, W * 0.5, H * 0.48, Math.max(W, H) * 0.8);
    v.addColorStop(0, 'rgba(0,0,0,0)');
    v.addColorStop(0.66, 'rgba(0,0,0,.16)');
    v.addColorStop(1, 'rgba(0,0,0,.58)');
    g2d.fillStyle = v;
    g2d.fillRect(0, 0, W, H);
  }

  function drawScreenGrid(W, H) {
    g2d.save();
    g2d.strokeStyle = 'rgba(120,150,255,.035)';
    g2d.lineWidth = 1;
    g2d.beginPath();
    for (var x = 0; x <= W; x += 32) {
      g2d.moveTo(x + 0.5, 0);
      g2d.lineTo(x + 0.5, H);
    }
    for (var y = 0; y <= H; y += 32) {
      g2d.moveTo(0, y + 0.5);
      g2d.lineTo(W, y + 0.5);
    }
    g2d.stroke();
    g2d.restore();
  }

  function drawGround(proj) {
    var a = proj.project({ x: -9, y: 0, z: -6 });
    var b = proj.project({ x: 9, y: 0, z: -6 });
    var c = proj.project({ x: 9, y: 0, z: 6 });
    var d = proj.project({ x: -9, y: 0, z: 6 });
    if (!a || !b || !c || !d) return;
    var minY = Math.min(a.y, b.y, c.y, d.y);
    var maxY = Math.max(a.y, b.y, c.y, d.y);

    g2d.save();
    g2d.beginPath();
    g2d.moveTo(a.x, a.y);
    g2d.lineTo(b.x, b.y);
    g2d.lineTo(c.x, c.y);
    g2d.lineTo(d.x, d.y);
    g2d.closePath();
    var floor = g2d.createLinearGradient(0, minY, 0, maxY);
    floor.addColorStop(0, 'rgba(10,16,32,.94)');
    floor.addColorStop(0.55, 'rgba(7,11,23,.97)');
    floor.addColorStop(1, 'rgba(4,6,12,.99)');
    g2d.fillStyle = floor;
    g2d.fill();
    g2d.strokeStyle = 'rgba(90,120,255,.22)';
    g2d.lineWidth = 1;
    g2d.stroke();
    g2d.clip();

    var origin = proj.project({ x: 0, y: 0, z: 0 });
    if (origin) {
      var rr = Math.max(120, Math.hypot(b.x - a.x, b.y - a.y) * 0.9);
      var pool = g2d.createRadialGradient(origin.x, origin.y, 8, origin.x, origin.y, rr);
      pool.addColorStop(0, 'rgba(43,75,255,.20)');
      pool.addColorStop(0.42, 'rgba(43,75,255,.07)');
      pool.addColorStop(1, 'rgba(43,75,255,0)');
      g2d.fillStyle = pool;
      g2d.fillRect(0, 0, state.w, state.h);
    }

    var x, z, p1, p2;
    g2d.beginPath();
    g2d.strokeStyle = 'rgba(100,130,255,.06)';
    g2d.lineWidth = 1;
    for (x = -9; x <= 9; x += 1) {
      if (x % 5 === 0) continue;
      p1 = proj.project({ x: x, y: 0.005, z: -6 });
      p2 = proj.project({ x: x, y: 0.005, z: 6 });
      if (p1 && p2) { g2d.moveTo(p1.x, p1.y); g2d.lineTo(p2.x, p2.y); }
    }
    for (z = -6; z <= 6; z += 1) {
      if (z % 5 === 0) continue;
      p1 = proj.project({ x: -9, y: 0.005, z: z });
      p2 = proj.project({ x: 9, y: 0.005, z: z });
      if (p1 && p2) { g2d.moveTo(p1.x, p1.y); g2d.lineTo(p2.x, p2.y); }
    }
    g2d.stroke();

    g2d.beginPath();
    g2d.strokeStyle = 'rgba(100,130,255,.16)';
    g2d.lineWidth = 1;
    for (x = -5; x <= 5; x += 5) {
      p1 = proj.project({ x: x, y: 0.006, z: -6 });
      p2 = proj.project({ x: x, y: 0.006, z: 6 });
      if (p1 && p2) { g2d.moveTo(p1.x, p1.y); g2d.lineTo(p2.x, p2.y); }
    }
    for (z = -5; z <= 5; z += 5) {
      p1 = proj.project({ x: -9, y: 0.006, z: z });
      p2 = proj.project({ x: 9, y: 0.006, z: z });
      if (p1 && p2) { g2d.moveTo(p1.x, p1.y); g2d.lineTo(p2.x, p2.y); }
    }
    g2d.stroke();
    g2d.restore();
  }

  function drawWall(proj) {
    if (proj.eye.z <= -3.2) return;
    var a = proj.project({ x: -7.5, y: 0, z: -3.2 });
    var b = proj.project({ x: 7.5, y: 0, z: -3.2 });
    var c = proj.project({ x: 7.5, y: 8.6, z: -3.2 });
    var d = proj.project({ x: -7.5, y: 8.6, z: -3.2 });
    if (!a || !b || !c || !d) return;
    g2d.beginPath();
    g2d.moveTo(a.x, a.y);
    g2d.lineTo(b.x, b.y);
    g2d.lineTo(c.x, c.y);
    g2d.lineTo(d.x, d.y);
    g2d.closePath();
    var wall = g2d.createLinearGradient(0, c.y, 0, a.y);
    wall.addColorStop(0, 'rgba(12,18,36,.72)');
    wall.addColorStop(1, 'rgba(6,9,18,.92)');
    g2d.fillStyle = wall;
    g2d.fill();
    g2d.strokeStyle = 'rgba(255,106,43,.38)';
    g2d.lineWidth = 1;
    g2d.stroke();

    g2d.save();
    g2d.beginPath();
    g2d.strokeStyle = 'rgba(255,106,43,.10)';
    g2d.lineWidth = 1;
    var i, p1, p2;
    for (i = -7.2; i <= 7.2; i += 1.2) {
      p1 = proj.project({ x: i, y: 0, z: -3.2 });
      p2 = proj.project({ x: i, y: 8.6, z: -3.2 });
      if (p1 && p2) { g2d.moveTo(p1.x, p1.y); g2d.lineTo(p2.x, p2.y); }
    }
    for (i = 0.8; i < 8.6; i += 0.8) {
      p1 = proj.project({ x: -7.5, y: i, z: -3.2 });
      p2 = proj.project({ x: 7.5, y: i, z: -3.2 });
      if (p1 && p2) { g2d.moveTo(p1.x, p1.y); g2d.lineTo(p2.x, p2.y); }
    }
    g2d.stroke();
    g2d.restore();
  }

  /* ---------- 场景 A：训练工厂 ---------- */

  function addBeltArrow(items, proj, x) {
    addLine(items, proj, { x: x - 0.25, y: 0.7, z: -0.28 }, { x: x + 0.22, y: 0.7, z: 0 }, {
      color: 'rgba(150,180,255,.75)', width: 1.5, glow: 'rgba(43,75,255,.5)', glowBlur: 8, bias: 0.05, order: 1
    });
    addLine(items, proj, { x: x - 0.25, y: 0.7, z: 0.28 }, { x: x + 0.22, y: 0.7, z: 0 }, {
      color: 'rgba(150,180,255,.75)', width: 1.5, glow: 'rgba(43,75,255,.5)', glowBlur: 8, bias: 0.05, order: 1
    });
  }

  function addStationIcon(items, proj, st) {
    var z = PLATFORM_Z;
    if (st.id === 'read') {
      var books = [[-0.12, 0.995], [0.06, 1.13], [0.18, 1.265]];
      for (var i = 0; i < books.length; i += 1) {
        var rot = books[i][0], y = books[i][1];
        addBox(items, proj, { x: st.x, y: y, z: z, w: 1.4, h: 0.12, d: 1.0, rot: rot, color: '#fffdf8' });
        var c = Math.cos(rot), s = Math.sin(rot);
        var lx = -0.64;
        addBox(items, proj, {
          x: st.x + lx * c, y: y, z: z - lx * s,
          w: 0.12, h: 0.13, d: 1.0, rot: rot, color: '#1f3bff'
        });
      }
    } else if (st.id === 'sft') {
      addBox(items, proj, { x: st.x, y: 1.01, z: z, w: 1.6, h: 0.08, d: 1.0, color: '#fffdf8' });
      for (var j = 0; j < 3; j += 1) {
        addLine(items, proj, { x: st.x - 0.55, y: 1.052, z: z - 0.3 + j * 0.3 }, { x: st.x + 0.55, y: 1.052, z: z - 0.3 + j * 0.3 }, {
          color: '#1f3bff', width: 2, bias: 0.02, order: 1
        });
      }
    } else if (st.id === 'rl') {
      var heights = [0.5, 0.8, 1.15];
      var colors = ['#1f3bff', '#1f3bff', '#ff5a1f'];
      for (var k = 0; k < 3; k += 1) {
        addBox(items, proj, {
          x: st.x - 0.55 + k * 0.55, y: PLATFORM_TOP + heights[k] / 2, z: z,
          w: 0.22, h: heights[k], d: 0.24, color: colors[k]
        });
      }
    } else {
      addBox(items, proj, { x: st.x - 0.55, y: PLATFORM_TOP + 0.25, z: z + 0.25, w: 0.9, h: 0.5, d: 0.7, color: '#fffdf8' });
      addBox(items, proj, { x: st.x + 0.15, y: PLATFORM_TOP + 0.6, z: z - 0.32, w: 1.8, h: 1.2, d: 0.08, color: '#14161b' });
      for (var m = 0; m < 3; m += 1) {
        addLine(items, proj, {
          x: st.x + 0.15 - 0.7, y: PLATFORM_TOP + 0.28 + m * 0.24, z: z - 0.275
        }, {
          x: st.x + 0.15 + 0.7, y: PLATFORM_TOP + 0.28 + m * 0.24, z: z - 0.275
        }, { color: '#f3f0e7', width: 1.5, bias: 0.02, order: 1 });
      }
    }
  }

  function addRing(items, proj, cx, cz, radius, opts) {
    opts = opts || {};
    var pts = [];
    for (var i = 0; i <= 64; i += 1) {
      var a = i / 64 * TAU;
      pts.push({ x: cx + Math.cos(a) * radius, y: 0.022, z: cz + Math.sin(a) * radius });
    }
    addLoop(items, proj, pts, opts);
  }

  function addFloorGlow(items, proj, cx, cz, rgb, radius) {
    var q = proj.project({ x: cx, y: 0.012, z: cz });
    if (!q) return;
    var r = clamp(radius * proj.focal / Math.max(q.z, 0.1), 20, 620);
    items.push({
      depth: 900,
      order: -1.5,
      draw: function (g) {
        g.save();
        g.translate(q.x, q.y);
        g.scale(1, 0.3);
        var grad = g.createRadialGradient(0, 0, 0, 0, 0, r);
        grad.addColorStop(0, 'rgba(' + rgb + ',.20)');
        grad.addColorStop(0.5, 'rgba(' + rgb + ',.06)');
        grad.addColorStop(1, 'rgba(' + rgb + ',0)');
        g.fillStyle = grad;
        g.beginPath();
        g.arc(0, 0, r, 0, TAU);
        g.fill();
        g.restore();
      }
    });
  }

  function addBeam(items, proj, x, z, rgb) {
    var topL = proj.project({ x: x - 0.9, y: 8.2, z: z });
    var topR = proj.project({ x: x + 0.9, y: 8.2, z: z });
    var botR = proj.project({ x: x + 0.5, y: 1.0, z: z });
    var botL = proj.project({ x: x - 0.5, y: 1.0, z: z });
    if (!topL || !topR || !botR || !botL) return;
    items.push({
      depth: 999,
      order: -2,
      draw: function (g) {
        var grad = g.createLinearGradient(0, topL.y, 0, botL.y);
        grad.addColorStop(0, 'rgba(' + rgb + ',0)');
        grad.addColorStop(0.55, 'rgba(' + rgb + ',.035)');
        grad.addColorStop(1, 'rgba(' + rgb + ',.11)');
        g.fillStyle = grad;
        g.beginPath();
        g.moveTo(topL.x, topL.y);
        g.lineTo(topR.x, topR.y);
        g.lineTo(botR.x, botR.y);
        g.lineTo(botL.x, botL.y);
        g.closePath();
        g.fill();
      }
    });
    addLine(items, proj, { x: x, y: 1.0, z: z }, { x: x, y: 8.2, z: z }, {
      color: 'rgba(' + rgb + ',.55)', width: 1, glow: 'rgba(' + rgb + ',.65)', glowBlur: 14, bias: 0.02, order: -1
    });
  }

  function buildFactory(proj) {
    var items = [];
    drawGround(proj);

    addFloorGlow(items, proj, 0, PLATFORM_Z, '43,75,255', 7.6);
    addRing(items, proj, 0, PLATFORM_Z, 8.4, {
      color: 'rgba(100,140,255,.24)', width: 1.2, glow: 'rgba(43,75,255,.35)', glowBlur: 18, bias: 0.55, order: -1
    });
    addRing(items, proj, 0, PLATFORM_Z, 7.0, {
      color: 'rgba(100,140,255,.16)', width: 1, bias: 0.55, order: -1
    });
    addRing(items, proj, 0, PLATFORM_Z, 5.6, {
      color: 'rgba(100,140,255,.12)', width: 1, bias: 0.55, order: -1
    });
    for (var bi = 0; bi < STATIONS.length; bi += 1) {
      addBeam(items, proj, STATIONS[bi].x, PLATFORM_Z, STATIONS[bi].id === 'rl' ? '255,106,43' : '43,75,255');
    }
    addBeam(items, proj, 0, PLATFORM_Z, '43,75,255');

    addLine(items, proj, { x: -8, y: 0.012, z: -2.9 }, { x: 8, y: 0.012, z: -2.9 }, {
      color: 'rgba(20,22,27,.1)', width: 1, dash: [4, 4], bias: 0.4
    });
    addLine(items, proj, { x: -8, y: 0.012, z: 1.6 }, { x: 8, y: 0.012, z: 1.6 }, {
      color: 'rgba(20,22,27,.1)', width: 1, dash: [4, 4], bias: 0.4
    });

    var legs = [-7, -3.5, 0, 3.5, 7];
    for (var li = 0; li < legs.length; li += 1) {
      addBox(items, proj, {
        x: legs[li], y: 0.3, z: 0, w: 0.12, h: 0.6, d: 0.12,
        color: '#141B2E', topColor: '#223056', topStroke: 'rgba(100,140,255,.35)'
      });
    }
    addBox(items, proj, {
      x: 0, y: 0.62, z: 0, w: 17, h: 0.12, d: 1.1,
      color: '#16203A', topColor: '#223056', topStroke: 'rgba(120,150,255,.45)', glow: 'rgba(43,75,255,.25)', glowBlur: 10
    });
    addBox(items, proj, {
      x: 0, y: 0.37, z: 0.62, w: 17, h: 0.5, d: 0.12,
      color: '#0E1526', topColor: '#1A2542'
    });
    addBox(items, proj, {
      x: 0, y: 0.37, z: -0.62, w: 17, h: 0.5, d: 0.12,
      color: '#0E1526', topColor: '#1A2542'
    });
    addLine(items, proj, { x: -8.4, y: 0.64, z: 0.62 }, { x: 8.4, y: 0.64, z: 0.62 }, {
      color: 'rgba(110,150,255,.55)', width: 1, glow: 'rgba(43,75,255,.55)', glowBlur: 10, bias: 0.1, order: 1
    });
    addLine(items, proj, { x: -8.4, y: 0.64, z: -0.62 }, { x: 8.4, y: 0.64, z: -0.62 }, {
      color: 'rgba(110,150,255,.55)', width: 1, glow: 'rgba(43,75,255,.55)', glowBlur: 10, bias: 0.1, order: 1
    });

    addBox(items, proj, {
      x: -8.7, y: 0.8, z: 0, w: 1.2, h: 1.2, d: 1.2,
      color: '#0C1220', topColor: '#1A2542', topStroke: 'rgba(120,150,255,.55)', glow: 'rgba(43,75,255,.35)', glowBlur: 12
    });
    addText(items, proj, { x: -8.7, y: 0.82, z: 0.62 }, 'DATA', {
      font: '8px "Cascadia Code", Consolas, monospace', color: '#c9d4ff', align: 'center',
      bias: 0.1, order: 1
    });
    addBox(items, proj, {
      x: 8.7, y: 0.55, z: 0, w: 1.3, h: 1.1, d: 1.3,
      color: '#0C1220', topColor: '#1A2542', topStroke: 'rgba(255,150,90,.5)', glow: 'rgba(255,106,43,.3)', glowBlur: 12
    });
    addText(items, proj, { x: 8.7, y: 0.6, z: 0.66 }, 'CKPT', {
      font: '8px "Cascadia Code", Consolas, monospace', color: '#ffd9c9', align: 'center',
      bias: 0.1, order: 1
    });

    for (var si = 0; si < STATIONS.length; si += 1) {
      var st = STATIONS[si];
      var flashing = state.t - state.flash[st.id] < 0.25;
      addBox(items, proj, {
        x: st.x, y: PLATFORM_Y, z: PLATFORM_Z, w: 2.7, h: 0.95, d: 2.0,
        color: '#E9E4D6', topColor: flashing ? '#FFD9C9' : '#CBD5FF',
        topStroke: 'rgba(150,180,255,.75)', glow: 'rgba(43,75,255,.42)', glowBlur: 12, lineWidth: 1.2
      });
      addLine(items, proj, {
        x: st.x - 1.32, y: 0.55, z: PLATFORM_Z + 1.005
      }, {
        x: st.x + 1.32, y: 0.55, z: PLATFORM_Z + 1.005
      }, {
        color: st.id === 'rl' ? 'rgba(255,136,80,.85)' : 'rgba(120,155,255,.8)',
        width: 1.2,
        glow: st.id === 'rl' ? 'rgba(255,106,43,.6)' : 'rgba(43,75,255,.55)',
        glowBlur: 10, bias: 0.08, order: 1
      });
      addStationIcon(items, proj, st);
      if (state.selected.factory === st.id) {
        var y = PLATFORM_TOP + 0.012;
        addLoop(items, proj, [
          { x: st.x - 1.32, y: y, z: PLATFORM_Z - 0.97 },
          { x: st.x + 1.32, y: y, z: PLATFORM_Z - 0.97 },
          { x: st.x + 1.32, y: y, z: PLATFORM_Z + 0.97 },
          { x: st.x - 1.32, y: y, z: PLATFORM_Z + 0.97 }
        ], { color: '#ff8a50', width: 3, glow: 'rgba(255,106,43,.7)', glowBlur: 16, bias: 0.06, order: 0 });
      }
      addPickBox('station', st.id, { x: st.x, y: 1.1, z: PLATFORM_Z, w: 2.7, h: 2.2, d: 2.0 });
    }

    var offset = state.t % 1.4;
    for (var ai = 0; ai < 12; ai += 1) {
      var ax = -8.2 + ai * 1.45 + offset;
      if (ax < -8.3 || ax > 8.3) continue;
      addBeltArrow(items, proj, ax);
    }

    for (var pi = 0; pi < state.particles.length; pi += 1) {
      var p = state.particles[pi];
      var q = proj.project({ x: p.x, y: 0.94, z: p.z });
      if (!q) continue;
      var size = clamp(0.34 * proj.focal / q.z, 2.5, 13);
      (function (qq, sz, kind) {
        var rgb = kind ? '255,106,43' : '43,75,255';
        items.push({
          depth: qq.z,
          order: 1,
          draw: function (g) {
            g.save();
            g.globalCompositeOperation = 'lighter';
            g.translate(qq.x, qq.y);
            g.scale(2.8, 1);
            var rg = g.createRadialGradient(0, 0, 0, 0, 0, sz * 1.9);
            rg.addColorStop(0, 'rgba(' + rgb + ',.55)');
            rg.addColorStop(0.5, 'rgba(' + rgb + ',.18)');
            rg.addColorStop(1, 'rgba(' + rgb + ',0)');
            g.fillStyle = rg;
            g.beginPath();
            g.arc(0, 0, sz * 1.9, 0, TAU);
            g.fill();
            g.restore();
            g.save();
            g.shadowColor = 'rgba(' + rgb + ',.9)';
            g.shadowBlur = 12;
            g.fillStyle = '#fff';
            g.beginPath();
            g.arc(qq.x, qq.y, Math.max(1.6, sz * 0.34), 0, TAU);
            g.fill();
            g.restore();
          }
        });
      })(q, size, p.kind);
    }

    var rnd = mulberry32(41);
    for (var mi = 0; mi < 40; mi += 1) {
      var mx = -8 + rnd() * 16;
      var my = 1.6 + rnd() * 5.4;
      var mz = -2.6 + rnd() * 4.6;
      var drift = Math.sin(state.t * 0.35 + mi) * 0.18;
      var mq = proj.project({ x: mx + drift, y: my, z: mz });
      if (!mq) continue;
      var alpha = 0.12 + 0.3 * (0.5 + 0.5 * Math.sin(state.t * 0.8 + mi));
      (function (qq, a) {
        items.push({
          depth: qq.z,
          order: 2,
          draw: function (g) {
            g.save();
            g.globalCompositeOperation = 'lighter';
            g.fillStyle = 'rgba(170,200,255,' + a.toFixed(2) + ')';
            g.beginPath();
            g.arc(qq.x, qq.y, 1.1, 0, TAU);
            g.fill();
            g.restore();
          }
        });
      })(mq, alpha);
    }

    items.sort(function (a, b) { return (a.order - b.order) || (b.depth - a.depth); });
    for (var di = 0; di < items.length; di += 1) items[di].draw(g2d);
  }

  /* ---------- 场景 B：KV 内存墙 ---------- */

  function buildKV(proj) {
    var items = [];
    drawGround(proj);
    drawWall(proj);

    var wallY = towerY(WALL_GB);

    addLine(items, proj, { x: -7.5, y: wallY, z: -3.13 }, { x: 7.5, y: wallY, z: -3.13 }, {
      color: '#ff8a50', width: 1.5, glow: 'rgba(255,106,43,.7)', glowBlur: 14, dash: [6, 4], bias: 0.02
    });

    var axisX = -7.2, axisZ = -1.6;
    addLine(items, proj, { x: axisX, y: TOWER_Y0, z: axisZ }, { x: axisX, y: TOWER_Y1, z: axisZ }, {
      color: 'rgba(140,170,255,.55)', width: 1, glow: 'rgba(43,75,255,.35)', glowBlur: 10, bias: 0.3
    });
    var tickLabels = ['10MB', '100MB', '1GB', '10GB', '100GB', '1TB', '10TB', '100TB'];
    for (var ti = 0; ti < 8; ti += 1) {
      var gb = Math.pow(10, ti - 2);
      var y = towerY(gb);
      addLine(items, proj, { x: axisX - 0.18, y: y, z: axisZ }, { x: axisX + 0.18, y: y, z: axisZ }, {
        color: 'rgba(140,170,255,.6)', width: 1, bias: 0.3
      });
      addText(items, proj, { x: axisX - 0.28, y: y + 0.07, z: axisZ }, tickLabels[ti], {
        font: '8px "Cascadia Code", Consolas, monospace', color: 'rgba(190,210,255,.72)', align: 'right', bias: 0.32
      });
    }

    for (var mi = 0; mi < KV_MODELS.length; mi += 1) {
      var model = KV_MODELS[mi];
      var h = state.heights[model.id];
      var cRgb = hexToRgb(model.color);
      var rgb = cRgb.r + ',' + cRgb.g + ',' + cRgb.b;
      var overColor = model.id === 'v1' ? '#FF8A50' : '#FF6A2B';

      addFloorGlow(items, proj, model.x, 0, rgb, 2.6);
      addBox(items, proj, {
        x: model.x, y: 0.075, z: 0, w: 2.3, h: 0.15, d: 2.3,
        color: '#0C1220', topColor: '#1A2542', topStroke: 'rgba(120,150,255,.5)', glow: 'rgba(' + rgb + ',.35)', glowBlur: 12
      });

      if (h > wallY + 0.02) {
        addBox(items, proj, {
          x: model.x, y: wallY / 2, z: 0, w: 2.0, h: wallY, d: 2.0,
          color: model.color, alpha: 0.84, glow: model.color, glowBlur: 18, topStroke: 'rgba(255,255,255,.35)'
        });
        addBox(items, proj, {
          x: model.x, y: (wallY + h) / 2, z: 0, w: 2.0, h: h - wallY, d: 2.0,
          color: overColor, alpha: 0.84, glow: overColor, glowBlur: 18, topStroke: 'rgba(255,255,255,.35)'
        });
      } else {
        addBox(items, proj, {
          x: model.x, y: h / 2, z: 0, w: 2.0, h: h, d: 2.0,
          color: model.color, alpha: 0.84, glow: model.color, glowBlur: 18, topStroke: 'rgba(255,255,255,.35)'
        });
      }
      var capColor = h > wallY + 0.02 ? overColor : model.color;
      addBox(items, proj, {
        x: model.x, y: h + 0.04, z: 0, w: 2.06, h: 0.08, d: 2.06,
        color: capColor, glow: capColor, glowBlur: 20, topStroke: 'rgba(255,255,255,.55)'
      });

      var bandColor = model.id === 'v1' ? 'rgba(255,200,170,.18)' : 'rgba(210,225,255,.15)';
      for (var yy = 0.5; yy < h - 0.02; yy += 0.5) {
        addLine(items, proj, { x: model.x - 1.0, y: yy, z: 1.005 }, { x: model.x + 1.0, y: yy, z: 1.005 }, {
          color: bandColor, width: 1, bias: 0.025
        });
        addLine(items, proj, { x: model.x - 1.0, y: yy, z: -1.005 }, { x: model.x + 1.0, y: yy, z: -1.005 }, {
          color: bandColor, width: 1, bias: 0.025
        });
        addLine(items, proj, { x: model.x - 1.005, y: yy, z: -1.0 }, { x: model.x - 1.005, y: yy, z: 1.0 }, {
          color: bandColor, width: 1, bias: 0.025
        });
        addLine(items, proj, { x: model.x + 1.005, y: yy, z: -1.0 }, { x: model.x + 1.005, y: yy, z: 1.0 }, {
          color: bandColor, width: 1, bias: 0.025
        });
      }

      addLine(items, proj, { x: model.x, y: 0.1, z: 0 }, { x: model.x, y: h, z: 0 }, {
        color: 'rgba(' + rgb + ',.35)', width: 1, glow: 'rgba(' + rgb + ',.5)', glowBlur: 12, bias: 0.15, order: 1
      });

      var rndT = mulberry32(200 + mi * 17);
      for (var vi = 0; vi < 16; vi += 1) {
        var seedY = rndT();
        var vy = 0.15 + ((seedY + state.t * 0.035) % 1) * Math.max(0.2, h - 0.3);
        var vx = (rndT() * 2 - 1) * 0.72;
        var vz = (rndT() * 2 - 1) * 0.72;
        var vq = proj.project({ x: model.x + vx, y: vy, z: vz });
        if (!vq) continue;
        var va = 0.14 + 0.3 * (0.5 + 0.5 * Math.sin(state.t * 1.2 + vi));
        (function (qq, a, col) {
          items.push({
            depth: qq.z - 0.1,
            order: 2,
            draw: function (g) {
              g.save();
              g.globalCompositeOperation = 'lighter';
              g.fillStyle = 'rgba(' + col + ',' + a.toFixed(2) + ')';
              g.beginPath();
              g.arc(qq.x, qq.y, 1.2, 0, TAU);
              g.fill();
              g.restore();
            }
          });
        })(vq, va, rgb);
      }

      if (state.selected.kv === model.id) {
        var ring = [];
        for (var ri = 0; ri <= 32; ri += 1) {
          var ang = ri / 32 * TAU;
          ring.push({ x: model.x + Math.cos(ang) * 1.35, y: 0.172, z: Math.sin(ang) * 1.1 });
        }
        addLoop(items, proj, ring, {
          color: model.color, width: 2.5, glow: model.color, glowBlur: 14, bias: 0.05, order: 0
        });
      }

      addPickBox('tower', model.id, {
        x: model.x, y: h / 2, z: 0, w: 2.2, h: Math.max(h, 0.6), d: 2.2
      });
    }

    items.sort(function (a, b) { return (a.order - b.order) || (b.depth - a.depth); });
    for (var di = 0; di < items.length; di += 1) items[di].draw(g2d);
  }

  /* ---------- 帧绘制 ---------- */

  function drawFrame() {
    state.stats.draws += 1;
    state.stats.frames += 1;
    var cam = state.cameras[state.scene];
    cam.yaw = wrapAngle(cam.yaw);
    var proj = makeProjector(cam, state.w, state.h);
    state.lastProjector = proj;
    pickTargets.length = 0;

    g2d.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
    drawAmbient(state.w, state.h);
    drawScreenGrid(state.w, state.h);
    g2d.lineJoin = 'round';
    g2d.lineCap = 'round';

    if (state.scene === 'factory') buildFactory(proj);
    else buildKV(proj);
    drawVignette(state.w, state.h);

    updateLabels(proj);
  }

  function draw() {
    if (state.renderer !== 'canvas' || !g2d) return;
    if (!state.w || !state.h) {
      resize();
      if (!state.w || !state.h) return;
    }
    try {
      drawFrame();
    } catch (err) {
      handleRenderError(err);
    }
  }

  function handleRenderError(err) {
    var msg = (err && err.message) ? err.message : String(err || '');
    showFallback('渲染初始化失败' + (msg ? '：' + msg : ''));
  }

  /* ---------- 标签浮层 ---------- */

  function setLabel(el, q, W, H, opts) {
    if (!el) return;
    if (!q) {
      el.style.display = 'none';
      return;
    }
    el.style.display = '';
    var padX = opts && opts.padX ? opts.padX : 24;
    var padTop = opts && opts.padTop ? opts.padTop : 46;
    el.style.left = clamp(q.x, padX, W - padX) + 'px';
    el.style.top = clamp(q.y, padTop, H - 6) + 'px';
  }

  function updateLabels(proj) {
    var W = state.w, H = state.h;
    for (var i = 0; i < STATIONS.length; i += 1) {
      var st = STATIONS[i];
      var el = $('[data-3d-label="station-' + st.id + '"]');
      var q = proj.project({ x: st.x, y: 2.7, z: PLATFORM_Z });
      setLabel(el, q, W, H, { padX: 30, padTop: 34 });
      if (el) el.classList.toggle('active', state.selected.factory === st.id);
    }
    for (var j = 0; j < KV_MODELS.length; j += 1) {
      var m = KV_MODELS[j];
      var h = state.heights[m.id];
      var lel = $('[data-3d-label="tower-' + m.id + '"]');
      var lq = proj.project({ x: m.x, y: h + 0.35, z: 0 });
      setLabel(lel, lq, W, H, { padX: 62, padTop: 74 });
      if (lel) lel.classList.toggle('active', state.selected.kv === m.id);
    }
  }

  /* ---------- 场景与选中 ---------- */

  function updateStatus() {
    if (!els.status) return;
    if (state.scene === 'kv') {
      els.status.textContent = 'LOG SCALE';
      els.status.dataset.state = 'log';
    } else {
      els.status.textContent = state.running ? 'RUNNING' : 'PAUSED';
      els.status.dataset.state = state.running ? 'running' : 'paused';
    }
  }

  function updateCaption() {
    if (!els.caption) return;
    if (state.scene === 'factory') {
      var st = STATION_DATA[state.selected.factory] || STATION_DATA.read;
      els.caption.textContent = '训练工厂：四个平台 01 读 → 02 学 → 03 练 → 04 教。当前选中「' + st.char + '」。';
    } else {
      var ctx = CTX[state.ctxIndex], conc = CONC[state.concIndex];
      els.caption.textContent = ctx.label + ' × ' + conc.label + ' 并发：V4.1-Flash ' + fmtGB(state.gb.v41) +
        ' · V4-Flash ' + fmtGB(state.gb.v4flash) + ' · V1 ' + fmtGB(state.gb.v1) + '。塔高为对数尺度。';
    }
  }

  function syncSceneUI() {
    section.dataset.scene = state.scene;
    var btns = $$('[data-3d-scene]', section);
    for (var i = 0; i < btns.length; i += 1) {
      var on = btns[i].getAttribute('data-3d-scene') === state.scene;
      btns[i].setAttribute('aria-pressed', on ? 'true' : 'false');
      btns[i].classList.toggle('active', on);
    }
    if (els.panelFactory) els.panelFactory.hidden = state.scene !== 'factory';
    if (els.panelKv) els.panelKv.hidden = state.scene !== 'kv';
    if (els.camhint) {
      els.camhint.textContent = state.scene === 'factory'
        ? '拖拽旋转 · 滚轮缩放'
        : '拖拽旋转 · 滚轮缩放 · 对数塔高';
    }
    updateStatus();
    updateCaption();
    renderDetail();
  }

  function setScene(scene) {
    if (scene !== 'factory' && scene !== 'kv') return;
    state.scene = scene;
    syncSceneUI();
    if (scene === 'factory' && state.running) kick();
    else {
      stop();
      draw();
    }
  }

  function renderDetail() {
    var data = state.scene === 'factory'
      ? STATION_DATA[state.selected.factory]
      : TOWER_DATA[state.selected.kv];
    if (!data) return;
    els.detailKicker.textContent = data.kicker;
    els.detailTitle.textContent = data.title;
    els.detailBody.textContent = data.body;
    els.detailSrc.textContent = data.source;
    while (els.detailPoints.firstChild) els.detailPoints.removeChild(els.detailPoints.firstChild);
    for (var i = 0; i < data.points.length; i += 1) {
      var li = document.createElement('li');
      li.textContent = data.points[i];
      els.detailPoints.appendChild(li);
    }
  }

  function selectStation(id) {
    if (!STATION_DATA[id]) return false;
    state.selected.factory = id;
    var btns = $$('[data-3d-station]', section);
    for (var i = 0; i < btns.length; i += 1) {
      var on = btns[i].getAttribute('data-3d-station') === id;
      btns[i].setAttribute('aria-pressed', on ? 'true' : 'false');
      btns[i].classList.toggle('active', on);
    }
    var labels = $$('[data-3d-label^="station-"]', section);
    for (var j = 0; j < labels.length; j += 1) {
      labels[j].classList.toggle('active', labels[j].getAttribute('data-3d-label') === 'station-' + id);
    }
    if (state.scene === 'factory') {
      renderDetail();
      updateCaption();
      if (state.running) kick();
      else draw();
    }
    return true;
  }

  function selectTower(id) {
    if (!TOWER_DATA[id]) return false;
    state.selected.kv = id;
    var btns = $$('[data-3d-tower]', section);
    for (var i = 0; i < btns.length; i += 1) {
      var on = btns[i].getAttribute('data-3d-tower') === id;
      btns[i].setAttribute('aria-pressed', on ? 'true' : 'false');
      btns[i].classList.toggle('active', on);
    }
    var labels = $$('[data-3d-label^="tower-"]', section);
    for (var j = 0; j < labels.length; j += 1) {
      labels[j].classList.toggle('active', labels[j].getAttribute('data-3d-label') === 'tower-' + id);
    }
    if (state.scene === 'kv') {
      renderDetail();
      updateCaption();
      draw();
    }
    return true;
  }

  function setRunning(on) {
    state.running = !!on;
    if (els.run) els.run.setAttribute('aria-pressed', state.running ? 'true' : 'false');
    if (els.runLabel) els.runLabel.textContent = state.running ? '暂停' : '运行';
    if (!state.running) {
      for (var fi = 0; fi < STATIONS.length; fi += 1) state.flash[STATIONS[fi].id] = -9;
    }
    updateStatus();
    if (state.running) {
      lastFrame = 0;
      kick();
    } else {
      stop();
      draw();
    }
  }

  function advance(dt) {
    var worldSpeed = 0.5 + state.speed * 0.9;
    var step = worldSpeed * dt;
    state.t += step;
    state.spawnAcc += dt;
    while (state.spawnAcc >= 0.32) {
      state.spawnAcc -= 0.32;
      if (state.particles.length < 40) spawnParticle(-8.5, Math.random);
    }
    for (var i = 0; i < state.particles.length; i += 1) {
      var p = state.particles[i];
      var oldX = p.x;
      p.x += step;
      if (p.x > 9.2) {
        p.x = -8.7;
        p.z = (Math.random() * 2 - 1) * 0.35;
        state.particleSeq += 1;
        p.kind = state.particleSeq % 6 === 0;
      }
      for (var si = 0; si < STATIONS.length; si += 1) {
        var sx = STATIONS[si].x;
        if (oldX < sx && p.x >= sx) state.flash[STATIONS[si].id] = state.t;
      }
    }
    if (state.reduced) {
      for (var fi = 0; fi < STATIONS.length; fi += 1) state.flash[STATIONS[fi].id] = -9;
    }
  }

  function spawnParticle(x, rng) {
    state.particleSeq += 1;
    state.particles.push({
      x: x,
      z: (rng() * 2 - 1) * 0.35,
      kind: state.particleSeq % 6 === 0
    });
  }

  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function seedParticles(seed) {
    state.particles = [];
    state.particleSeq = 0;
    var rng = mulberry32(seed);
    for (var i = 0; i < 14; i += 1) {
      spawnParticle(-8 + i * (16 / 13), rng);
    }
  }

  /* ---------- 尺寸 / DPR ---------- */

  function resize() {
    if (!els.stage) return false;
    var rect = els.stage.getBoundingClientRect();
    var w = Math.max(0, Math.round(rect.width));
    var h = Math.max(0, Math.round(rect.height));
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    if (w === state.w && h === state.h && dpr === state.dpr && canvas.width) return false;
    state.w = w;
    state.h = h;
    state.dpr = dpr;
    if (w > 0 && h > 0 && g2d) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      g2d.setTransform(dpr, 0, 0, dpr, 0, 0);
      g2d.lineJoin = 'round';
      g2d.lineCap = 'round';
    }
    return true;
  }

  /* ---------- KV 更新 ---------- */

  function updateKV() {
    var ctx = CTX[state.ctxIndex];
    var conc = CONC[state.concIndex];
    if (els.ctxOut) els.ctxOut.textContent = ctx.label;
    if (els.concOut) els.concOut.textContent = conc.label;
    if (els.ctx) els.ctx.setAttribute('aria-valuetext', ctx.label + ' token');
    if (els.conc) els.conc.setAttribute('aria-valuetext', conc.label + ' 并发');

    for (var i = 0; i < KV_MODELS.length; i += 1) {
      var m = KV_MODELS[i];
      var gb = m.bpt * ctx.tokens * conc.n / 1e9;
      state.gb[m.id] = gb;
      state.heights[m.id] = towerY(gb);
      var text = fmtGB(gb);
      var valueEl = document.getElementById('lab3d-readout-' + m.id);
      var cardsEl = document.getElementById('lab3d-cards-' + m.id);
      var totalEl = $('[data-3d-total="' + m.id + '"]', section);
      var cards = Math.max(1, Math.ceil(gb / WALL_GB));
      if (valueEl) valueEl.textContent = text;
      if (cardsEl) cardsEl.textContent = cards + ' 张 80GB 卡';
      if (totalEl) totalEl.textContent = text;
      var btn = $('[data-3d-tower="' + m.id + '"]', section);
      if (btn) {
        btn.classList.toggle('over', gb > WALL_GB);
        btn.title = gb.toFixed(2) + ' GB';
        btn.setAttribute('aria-label', m.name + '，' + text + '，约 ' + cards + ' 张 80GB 卡');
      }
    }
    updateCaption();
  }

  /* ---------- 运行循环 ---------- */

  function stop() {
    if (raf) {
      cancelAnimationFrame(raf);
      raf = 0;
    }
  }

  function kick() {
    if (raf || !g2d || state.renderer !== 'canvas') return;
    if (!state.running || state.scene !== 'factory' || !state.visible || document.hidden || state.isShot) return;
    lastFrame = 0;
    raf = requestAnimationFrame(tick);
  }

  function tick(now) {
    raf = 0;
    if (!state.running || state.scene !== 'factory' || !state.visible || document.hidden || state.renderer !== 'canvas') return;
    var dt = lastFrame ? Math.min(0.06, Math.max(0, (now - lastFrame) / 1000)) : 0.016;
    lastFrame = now;
    advance(dt);
    draw();
    if (state.running && state.renderer === 'canvas') raf = requestAnimationFrame(tick);
  }

  /* ---------- 视角 ---------- */

  function defaultZoom(scene) {
    var narrow = (els.stage ? els.stage.clientWidth : state.w) < 560;
    if (scene === 'factory') return narrow ? 0.72 : 1.00;
    return narrow ? 0.78 : 0.95;
  }

  function resetView() {
    var cam = state.cameras[state.scene];
    if (state.scene === 'factory') {
      cam.yaw = -0.58;
      cam.pitch = 0.38;
      cam.zoom = defaultZoom('factory');
    } else {
      cam.yaw = -0.60;
      cam.pitch = 0.20;
      cam.zoom = defaultZoom('kv');
    }
    cam.userChanged = false;
    if (state.scene === 'factory' && state.running) kick();
    else draw();
  }

  function rotateCamera(dyaw, dpitch) {
    var cam = state.cameras[state.scene];
    cam.yaw = wrapAngle(cam.yaw + dyaw);
    cam.pitch = clamp(cam.pitch + dpitch, 0.08, 1.15);
    cam.userChanged = true;
    if (!(state.scene === 'factory' && state.running && state.visible)) draw();
  }

  function zoomCamera(factor) {
    var cam = state.cameras[state.scene];
    cam.zoom = clamp(cam.zoom * factor, 0.6, 2.2);
    cam.userChanged = true;
    if (!(state.scene === 'factory' && state.running && state.visible)) draw();
  }

  /* ---------- 拾取 ---------- */

  function pick(x, y) {
    var best = null;
    for (var i = 0; i < pickTargets.length; i += 1) {
      var t = pickTargets[i];
      if (x >= t.x0 - 6 && x <= t.x1 + 6 && y >= t.y0 - 6 && y <= t.y1 + 6) {
        if (!best || t.depth < best.depth) best = t;
      }
    }
    return best;
  }

  function getScreenPoint(kind, id) {
    if (state.renderer !== 'canvas' || !state.w || !state.h) return null;
    var proj = makeProjector(state.cameras[state.scene], state.w, state.h);
    var p3 = null;
    if (kind === 'station') {
      for (var i = 0; i < STATIONS.length; i += 1) {
        if (STATIONS[i].id === id) p3 = { x: STATIONS[i].x, y: PLATFORM_TOP, z: PLATFORM_Z };
      }
    } else if (kind === 'tower') {
      for (var j = 0; j < KV_MODELS.length; j += 1) {
        if (KV_MODELS[j].id === id) p3 = { x: KV_MODELS[j].x, y: state.heights[id] * 0.5, z: 0 };
      }
    }
    if (!p3) return null;
    var q = proj.project(p3);
    if (!q || q.x < 0 || q.x > state.w || q.y < 0 || q.y > state.h) return null;
    return { x: q.x, y: q.y };
  }

  /* ---------- 像素统计 ---------- */

  function pixelStats() {
    if (!g2d || state.renderer !== 'canvas') {
      return { w: 0, h: 0, total: 0, nonBg: 0, cobalt: 0, orange: 0, hash: 0 };
    }
    var w = canvas.width, h = canvas.height;
    if (!w || !h) return { w: w, h: h, total: 0, nonBg: 0, cobalt: 0, orange: 0, hash: 0 };
    var data;
    try {
      data = g2d.getImageData(0, 0, w, h).data;
    } catch (err) {
      return { w: w, h: h, total: 0, nonBg: 0, cobalt: 0, orange: 0, hash: 0 };
    }
    var step = Math.max(1, Math.floor(Math.min(w, h) / 160));
    var total = 0, nonBg = 0, cobalt = 0, orange = 0;
    var hash = 2166136261;
    for (var y = 0; y < h; y += step) {
      for (var x = 0; x < w; x += step) {
        var idx = (y * w + x) * 4;
        var r = data[idx], g = data[idx + 1], b = data[idx + 2];
        total += 1;
        if (Math.abs(r - 255) + Math.abs(g - 253) + Math.abs(b - 248) > 24) nonBg += 1;
        if (b > 170 && b - r > 70 && b - g > 50) cobalt += 1;
        if (r > 190 && r - b > 110 && r - g > 70) orange += 1;
        hash = ((hash ^ r) * 16777619) >>> 0;
        hash = ((hash ^ g) * 16777619) >>> 0;
        hash = ((hash ^ b) * 16777619) >>> 0;
      }
    }
    return { w: w, h: h, total: total, nonBg: nonBg, cobalt: cobalt, orange: orange, hash: hash };
  }

  /* ---------- 降级 ---------- */

  function showFallback(reason) {
    state.renderer = 'fallback';
    state.failReason = reason;
    section.classList.add('is-fallback');
    section.classList.remove('is-ready');
    section.dataset.renderer = 'fallback';
    stop();
    if (els.caption) {
      els.caption.textContent = '静态图解模式：训练工厂与 KV 内存墙。Canvas 不可用（' + reason + '）。';
    }
    if (isTest) {
      state.testFailed = true;
      writeFail('Canvas 2D 不可用：' + reason);
    }
  }

  function writeFail(message) {
    if (!els.selftest || !els.selftestResult) return;
    els.selftest.hidden = false;
    els.selftest.dataset.result = 'fail';
    els.selftestResult.textContent = '3D SELFTEST FAIL: ' + message;
    document.body.dataset.selftest = 'fail';
  }

  /* ---------- 交互 ---------- */

  function onPointerDown(e) {
    if (state.renderer !== 'canvas') return;
    e.preventDefault();
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    try { canvas.setPointerCapture(e.pointerId); } catch (err) {}
    if (pointers.size === 1) {
      drag = { id: e.pointerId, x: e.clientX, y: e.clientY, moved: 0, t: nowMs() };
      suppress = false;
    } else if (pointers.size === 2) {
      drag = null;
      suppress = true;
      var arr = [];
      pointers.forEach(function (v) { arr.push(v); });
      var cam = state.cameras[state.scene];
      pinch = { d: Math.hypot(arr[0].x - arr[1].x, arr[0].y - arr[1].y), zoom: cam.zoom };
    }
  }

  function onPointerMove(e) {
    var p = pointers.get(e.pointerId);
    if (!p) {
      if (!drag && !pinch && e.pointerType !== 'touch') {
        var r = canvas.getBoundingClientRect();
        var hit = pick(e.clientX - r.left, e.clientY - r.top);
        state.hover = hit ? hit.kind + ':' + hit.id : null;
        canvas.style.cursor = hit ? 'pointer' : 'grab';
      }
      return;
    }
    p.x = e.clientX;
    p.y = e.clientY;
    if (pinch && pointers.size >= 2) {
      var arr = [];
      pointers.forEach(function (v) { arr.push(v); });
      var d = Math.hypot(arr[0].x - arr[1].x, arr[0].y - arr[1].y);
      if (pinch.d > 4) {
        var cam = state.cameras[state.scene];
        cam.zoom = clamp(pinch.zoom * d / pinch.d, 0.6, 2.2);
        cam.userChanged = true;
        if (!(state.scene === 'factory' && state.running && state.visible)) draw();
      }
      return;
    }
    if (drag && drag.id === e.pointerId) {
      var dx = e.clientX - drag.x;
      var dy = e.clientY - drag.y;
      drag.x = e.clientX;
      drag.y = e.clientY;
      drag.moved += Math.hypot(dx, dy);
      var cam2 = state.cameras[state.scene];
      cam2.yaw = wrapAngle(cam2.yaw - dx * 0.008);
      cam2.pitch = clamp(cam2.pitch + dy * 0.006, 0.08, 1.15);
      cam2.userChanged = true;
      if (!(state.scene === 'factory' && state.running && state.visible)) draw();
    }
  }

  function onPointerUp(e) {
    var wasSuppress = suppress;
    var dragInfo = drag;
    pointers.delete(e.pointerId);
    try { canvas.releasePointerCapture(e.pointerId); } catch (err) {}
    if (pointers.size < 2) pinch = null;
    if (pointers.size === 0) {
      if (!wasSuppress && dragInfo && dragInfo.id === e.pointerId &&
          dragInfo.moved < 6 && (nowMs() - dragInfo.t) < 600) {
        var r = canvas.getBoundingClientRect();
        var hit = pick(e.clientX - r.left, e.clientY - r.top);
        if (hit) {
          if (hit.kind === 'station') selectStation(hit.id);
          else selectTower(hit.id);
        }
      }
      drag = null;
      suppress = false;
    }
  }

  function onPointerCancel(e) {
    pointers.delete(e.pointerId);
    try { canvas.releasePointerCapture(e.pointerId); } catch (err) {}
    if (pointers.size < 2) pinch = null;
    if (pointers.size === 0) {
      drag = null;
      suppress = false;
    }
  }

  function onWheel(e) {
    if (state.renderer !== 'canvas') return;
    e.preventDefault();
    var mul = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 100 : 1;
    var dy = e.deltaY * mul;
    var cam = state.cameras[state.scene];
    cam.zoom = clamp(cam.zoom * Math.exp(-dy * 0.0012), 0.6, 2.2);
    cam.userChanged = true;
    if (!(state.scene === 'factory' && state.running && state.visible)) draw();
  }

  function onKeyDown(e) {
    var cam = state.cameras[state.scene];
    var used = true;
    switch (e.key) {
      case 'ArrowLeft': cam.yaw = wrapAngle(cam.yaw + 0.12); break;
      case 'ArrowRight': cam.yaw = wrapAngle(cam.yaw - 0.12); break;
      case 'ArrowUp': cam.pitch = clamp(cam.pitch + 0.08, 0.08, 1.15); break;
      case 'ArrowDown': cam.pitch = clamp(cam.pitch - 0.08, 0.08, 1.15); break;
      case '+': case '=': cam.zoom = clamp(cam.zoom * 1.1, 0.6, 2.2); break;
      case '-': case '_': cam.zoom = clamp(cam.zoom / 1.1, 0.6, 2.2); break;
      case 'Home':
        e.preventDefault();
        resetView();
        return;
      default: used = false;
    }
    if (used) {
      e.preventDefault();
      cam.userChanged = true;
      if (!(state.scene === 'factory' && state.running && state.visible)) draw();
    }
  }

  function bindEvents() {
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointercancel', onPointerCancel);
    canvas.addEventListener('wheel', onWheel, { passive: false });
    canvas.addEventListener('keydown', onKeyDown);

    $$('[data-3d-scene]', section).forEach(function (btn) {
      btn.addEventListener('click', function () { setScene(btn.getAttribute('data-3d-scene')); });
    });
    $$('[data-3d-station]', section).forEach(function (btn) {
      btn.addEventListener('click', function () { selectStation(btn.getAttribute('data-3d-station')); });
    });
    $$('[data-3d-tower]', section).forEach(function (btn) {
      btn.addEventListener('click', function () { selectTower(btn.getAttribute('data-3d-tower')); });
    });
    if (els.run) els.run.addEventListener('click', function () { setRunning(!state.running); });
    if (els.speed) {
      els.speed.addEventListener('input', function () {
        state.speed = clamp(Number(els.speed.value) || 1, 1, 10);
        if (els.speedOut) els.speedOut.textContent = String(state.speed);
        if (!state.running) draw();
      });
    }
    if (els.ctx) {
      els.ctx.addEventListener('input', function () {
        state.ctxIndex = clamp(Math.round(Number(els.ctx.value) || 0), 0, CTX.length - 1);
        updateKV();
        if (state.scene === 'factory' && state.running) kick();
        else draw();
      });
    }
    if (els.conc) {
      els.conc.addEventListener('input', function () {
        state.concIndex = clamp(Math.round(Number(els.conc.value) || 0), 0, CONC.length - 1);
        updateKV();
        if (state.scene === 'factory' && state.running) kick();
        else draw();
      });
    }
    if (els.reset) els.reset.addEventListener('click', resetView);
  }

  /* ---------- 观察器 ---------- */

  function computeVisible() {
    var r = section.getBoundingClientRect();
    return r.bottom > 0 && r.top < window.innerHeight && r.height > 0;
  }

  function refreshVisible() {
    var v = computeVisible();
    if (v === state.visible) return state.visible;
    state.visible = v;
    if (v) {
      if (state.running && state.scene === 'factory') {
        lastFrame = 0;
        kick();
      }
    } else {
      stop();
    }
    return state.visible;
  }

  function frameForTest(dt) {
    if (state.renderer !== 'canvas') return false;
    refreshVisible();
    if (!state.visible || document.hidden || state.scene !== 'factory' || !state.running) return false;
    advance(dt || 0.016);
    draw();
    return true;
  }

  function observe() {
    state.visible = computeVisible();

    if (window.IntersectionObserver) {
      io = new IntersectionObserver(function (entries) {
        for (var i = 0; i < entries.length; i += 1) {
          var next = entries[i].isIntersecting;
          if (next !== state.visible) {
            state.visible = next;
            if (state.visible) {
              if (state.running && state.scene === 'factory') {
                lastFrame = 0;
                kick();
              }
            } else {
              stop();
            }
          }
        }
      }, { threshold: 0.01 });
      io.observe(section);
    }

    window.addEventListener('scroll', refreshVisible, { passive: true });

    if (window.ResizeObserver && els.stage) {
      ro = new ResizeObserver(function () {
        if (resize()) draw();
      });
      ro.observe(els.stage);
    } else {
      window.addEventListener('resize', function () { if (resize()) draw(); });
    }
    window.addEventListener('resize', function () { if (resize()) draw(); });

    document.addEventListener('visibilitychange', function () {
      if (document.hidden) {
        stop();
      } else if (state.running && state.visible) {
        lastFrame = 0;
        kick();
      }
    });

    if (window.matchMedia) {
      mq = window.matchMedia('(prefers-reduced-motion: reduce)');
      state.reduced = !!mq.matches;
      if (mq.addEventListener) {
        mq.addEventListener('change', function (e) {
          state.reduced = !!e.matches;
          if (e.matches) setRunning(false);
        });
      }
    }
  }

  /* ---------- 自测 ---------- */

  function addCheck(name, pass, detail) {
    checks.push({ name: name, pass: !!pass, detail: detail || '' });
    if (els.selftestLog) {
      var li = document.createElement('li');
      li.textContent = (pass ? 'PASS ' : 'FAIL ') + name + (detail ? ' · ' + detail : '');
      els.selftestLog.appendChild(li);
    }
  }

  function wait(ms) {
    return new Promise(function (resolve) { setTimeout(resolve, ms); });
  }

  function textOf(id) {
    var el = document.getElementById(id);
    return el ? String(el.textContent || '').trim() : '';
  }

  function setRange(id, value) {
    var el = document.getElementById(id);
    if (!el) return;
    el.value = String(value);
    el.dispatchEvent(new Event('input', { bubbles: true }));
  }

  function tapCanvas(x, y) {
    var rect = canvas.getBoundingClientRect();
    var init = {
      bubbles: true, cancelable: true, composed: true,
      clientX: rect.left + x, clientY: rect.top + y,
      pointerId: 7, pointerType: 'mouse', isPrimary: true, button: 0
    };
    var Ctor = window.PointerEvent || window.MouseEvent;
    try {
      canvas.dispatchEvent(new Ctor('pointerdown', init));
      init.button = 0;
      canvas.dispatchEvent(new Ctor('pointerup', init));
    } catch (err) {
      var ev = new MouseEvent('pointerdown', init);
      canvas.dispatchEvent(ev);
      canvas.dispatchEvent(new MouseEvent('pointerup', init));
    }
  }

  function pointerEvent(type, x, y, id) {
    var rect = canvas.getBoundingClientRect();
    var init = {
      bubbles: true, cancelable: true, composed: true,
      clientX: rect.left + x, clientY: rect.top + y,
      pointerId: id, pointerType: 'touch', isPrimary: id === 11,
      button: 0, buttons: type === 'pointerup' ? 0 : 1
    };
    var Ctor = window.PointerEvent || window.MouseEvent;
    canvas.dispatchEvent(new Ctor(type, init));
  }

  function finishTest() {
    if (testTimer) {
      clearTimeout(testTimer);
      testTimer = 0;
    }
    if (state.testFailed) return;
    var failed = checks.filter(function (c) { return !c.pass; });
    if (failed.length) {
      state.testFailed = true;
      writeFail(failed[0].name + ': ' + (failed[0].detail || 'failed'));
      return;
    }
    if (els.selftestResult) els.selftestResult.textContent = '3D SELFTEST PASS';
    if (els.selftest) els.selftest.dataset.result = 'pass';
    document.body.dataset.selftest = 'pass';
  }

  async function runSelftest() {
    if (state.renderer !== 'canvas') {
      addCheck('canvas-init', false, state.failReason || 'renderer=fallback');
      finishTest();
      return;
    }
    try {
      setScene('factory');
      resetView();
      renderNow();
      await wait(60);

      var rect = canvas.getBoundingClientRect();
      addCheck('canvas-size', rect.width >= 280 && rect.height >= 320,
        Math.round(rect.width) + 'x' + Math.round(rect.height));
      var ratio = rect.width ? canvas.width / rect.width : 0;
      addCheck('dpr-cap', ratio >= 1 && ratio <= 2.01, ratio.toFixed(2));

      if (state.reduced) {
        addCheck('reduced-motion', state.running === false &&
          els.status.dataset.state === 'paused' && els.runLabel.textContent === '运行',
          'running=' + state.running + ' badge=' + els.status.textContent);
      }

      var a = pixelStats();
      addCheck('factory-pixels',
        a.total > 0 && a.nonBg > a.total * 0.08 && a.cobalt > a.total * 0.0015 && a.orange > a.total * 0.0003,
        'nonBg=' + a.nonBg + '/' + a.total + ' cobalt=' + a.cobalt + ' orange=' + a.orange);

      $('[data-3d-scene="kv"]').click();
      renderNow();
      await wait(20);
      var b = pixelStats();
      var kvPressed = $('[data-3d-scene="kv"]').getAttribute('aria-pressed') === 'true' &&
        $('[data-3d-scene="factory"]').getAttribute('aria-pressed') === 'false';
      addCheck('scene-switch',
        section.dataset.scene === 'kv' && kvPressed &&
        els.panelFactory.hidden === true && els.panelKv.hidden === false &&
        /GB|TB/.test(textOf('lab3d-readout-v41')) && b.hash !== a.hash &&
        els.caption.textContent.indexOf('塔高为对数尺度') >= 0,
        'hash ' + a.hash + ' -> ' + b.hash);

      setRange('lab3d-ctx', 0);
      setRange('lab3d-conc', 0);
      renderNow();
      var h0 = state.heights.v41;
      addCheck('ctx-64k',
        textOf('lab3d-ctx-out') === '64K' &&
        textOf('lab3d-readout-v41') === '57 MB' &&
        textOf('lab3d-readout-v4flash') === '228 MB' &&
        textOf('lab3d-readout-v1') === '24.9 GB',
        textOf('lab3d-readout-v41') + ' / ' + textOf('lab3d-readout-v4flash') + ' / ' + textOf('lab3d-readout-v1'));

      setRange('lab3d-conc', 4);
      renderNow();
      var c = pixelStats();
      var h1 = state.heights.v41;
      addCheck('conc-128',
        textOf('lab3d-conc-out') === '128' && textOf('lab3d-readout-v41') === '7.3 GB' &&
        h1 > h0 + 1 && c.hash !== b.hash,
        h0.toFixed(2) + ' -> ' + h1.toFixed(2));

      $('[data-3d-scene="factory"]').click();
      renderNow();
      var p = getScreenPoint('station', 'rl');
      addCheck('station-point', !!p, p ? Math.round(p.x) + ',' + Math.round(p.y) : 'null');
      if (p) tapCanvas(p.x, p.y);
      renderNow();
      addCheck('platform-click',
        state.selected.factory === 'rl' &&
        textOf('lab3d-detail-title').indexOf('练') >= 0 &&
        $('[data-3d-station="rl"]').getAttribute('aria-pressed') === 'true',
        textOf('lab3d-detail-title'));

      $('[data-3d-station="sft"]').click();
      renderNow();
      addCheck('station-button',
        state.selected.factory === 'sft' &&
        textOf('lab3d-detail-title').indexOf('学') >= 0 &&
        $('[data-3d-station="sft"]').getAttribute('aria-pressed') === 'true',
        textOf('lab3d-detail-title'));
      $('[data-3d-station="rl"]').click();
      renderNow();

      $('[data-3d-scene="kv"]').click();
      renderNow();
      var t = getScreenPoint('tower', 'v4flash');
      addCheck('tower-point', !!t, t ? Math.round(t.x) + ',' + Math.round(t.y) : 'null');
      if (t) tapCanvas(t.x, t.y);
      renderNow();
      addCheck('tower-click',
        state.selected.kv === 'v4flash' && textOf('lab3d-detail-title').indexOf('V4-Flash') >= 0 &&
        $('[data-3d-tower="v4flash"]').getAttribute('aria-pressed') === 'true',
        textOf('lab3d-detail-title'));

      $('[data-3d-scene="factory"]').click();
      renderNow();
      var before = state.running;
      els.run.click();
      renderNow();
      addCheck('run-pause',
        state.running === !before && textOf('lab3d-run-label') === (state.running ? '暂停' : '运行') &&
        els.status.dataset.state === (state.running ? 'running' : 'paused'),
        textOf('lab3d-run-label'));

      if (state.running) els.run.click();
      setRange('lab3d-speed', 9);
      renderNow();
      addCheck('speed-slider',
        textOf('lab3d-speed-out') === '9' && state.speed === 9 &&
        state.running === false && textOf('lab3d-run-label') === '运行',
        'speed=' + state.speed + ' running=' + state.running);

      var cam = state.cameras.factory;
      var yaw0 = cam.yaw;
      var cx = rect.width / 2, cy = rect.height / 2;
      pointerEvent('pointerdown', cx, cy, 11);
      pointerEvent('pointermove', cx + 80, cy, 11);
      pointerEvent('pointerup', cx + 80, cy, 11);
      var yaw1 = cam.yaw;
      addCheck('drag-rotate', Math.abs(yaw1 - yaw0) > 0.3, yaw0.toFixed(2) + ' -> ' + yaw1.toFixed(2));

      var zoom0 = cam.zoom;
      pointerEvent('pointerdown', cx - 40, cy, 21);
      pointerEvent('pointerdown', cx + 40, cy, 22);
      pointerEvent('pointermove', cx - 80, cy, 21);
      pointerEvent('pointermove', cx + 80, cy, 22);
      var zoom1 = cam.zoom;
      pointerEvent('pointermove', cx - 140, cy, 21);
      pointerEvent('pointermove', cx + 140, cy, 22);
      var zoomMax = cam.zoom;
      pointerEvent('pointermove', cx - 3, cy, 21);
      pointerEvent('pointermove', cx + 3, cy, 22);
      var zoomMin = cam.zoom;
      pointerEvent('pointerup', cx - 3, cy, 21);
      pointerEvent('pointerup', cx + 3, cy, 22);
      addCheck('pinch-zoom', zoom1 > zoom0 * 1.4 && zoom1 >= 0.6 && zoom1 <= 2.2,
        zoom0.toFixed(2) + ' -> ' + zoom1.toFixed(2));
      addCheck('pinch-clamp', zoomMax === 2.2 && zoomMin === 0.6,
        zoomMax.toFixed(2) + ' / ' + zoomMin.toFixed(2));
      resetView();
      renderNow();
      var resetZoom = state.narrow ? 0.72 : 1.00;
      addCheck('reset-view', cam.zoom === resetZoom && Math.abs(cam.yaw + 0.58) < 1e-6,
        'zoom=' + cam.zoom.toFixed(2) + ' yaw=' + cam.yaw.toFixed(2));

      try { canvas.focus({ preventScroll: true }); } catch (err2) { canvas.focus(); }
      var yawK = cam.yaw;
      canvas.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
      addCheck('keyboard-yaw', Math.abs(cam.yaw - yawK) > 0.1, yawK.toFixed(2) + ' -> ' + cam.yaw.toFixed(2));
      resetView();
      renderNow();

      if (state.running) els.run.click();
      var scrollBehavior = document.documentElement.style.scrollBehavior;
      document.documentElement.style.scrollBehavior = 'auto';
      var absTop = section.getBoundingClientRect().top + (window.scrollY || window.pageYOffset || 0) - 70;
      window.scrollTo(0, Math.max(0, absTop));
      await wait(250);
      var frozen = state.running === false;
      var fh1 = pixelStats().hash;
      var freezeStep = frameForTest(0.4);
      var fh2 = pixelStats().hash;
      addCheck('belt-freeze', frozen && freezeStep === false && fh1 === fh2,
        'running=' + state.running + ' hash ' + fh1 + ' -> ' + fh2);
      els.run.click();
      var mh1 = pixelStats().hash;
      var runStep = frameForTest(0.4);
      var mh2 = pixelStats().hash;
      addCheck('belt-run', runStep === true && mh1 !== mh2,
        'running=' + state.running + ' hash ' + mh1 + ' -> ' + mh2);

      var d0 = state.stats.draws;
      var gate1 = frameForTest(0.016);
      var gate2 = frameForTest(0.016);
      var d1 = state.stats.draws;
      addCheck('frame-gate-visible', gate1 && gate2 && d1 >= d0 + 2,
        d0 + ' -> ' + d1 + ' visible=' + state.visible + ' running=' + state.running);

      window.scrollTo(0, 0);
      await wait(800);
      var vis = refreshVisible();
      var e1 = state.stats.draws;
      var off1 = frameForTest(0.016);
      var off2 = frameForTest(0.016);
      var e2 = state.stats.draws;
      addCheck('offscreen-pause', vis === false && e1 === e2 && !off1 && !off2,
        'visible=' + vis + ' draws ' + e1 + ' -> ' + e2);
      document.documentElement.style.scrollBehavior = scrollBehavior;

      finishTest();
    } catch (err) {
      state.testFailed = true;
      writeFail((err && err.message) ? err.message : String(err));
    }
  }

  function startSelftest() {
    if (!els.selftest || !els.selftestResult) return;
    els.selftest.hidden = false;
    if (!state.testFailed) {
      els.selftestResult.textContent = '3D SELFTEST RUNNING...';
      els.selftest.dataset.result = 'running';
      document.body.dataset.selftest = 'running';
    }
    window.addEventListener('error', function (ev) {
      if (document.body.dataset.selftest === 'running') {
        state.testFailed = true;
        writeFail('脚本异常：' + (ev.message || 'unknown'));
      }
    });
    window.addEventListener('unhandledrejection', function (ev) {
      if (document.body.dataset.selftest === 'running') {
        state.testFailed = true;
        writeFail('Promise 异常：' + ((ev.reason && ev.reason.message) || ev.reason || 'unknown'));
      }
    });
    testTimer = setTimeout(function () {
      if (document.body.dataset.selftest === 'running') {
        state.testFailed = true;
        writeFail('timeout');
      }
    }, 8000);
    setTimeout(runSelftest, 80);
  }

  /* ---------- 公开 API ---------- */

  function renderNow() {
    if (state.renderer !== 'canvas') return;
    resize();
    draw();
  }

  function getState() {
    return {
      scene: state.scene,
      running: state.running,
      speed: state.speed,
      ctxIndex: state.ctxIndex,
      concIndex: state.concIndex,
      selected: { factory: state.selected.factory, kv: state.selected.kv },
      cameras: {
        factory: {
          yaw: state.cameras.factory.yaw, pitch: state.cameras.factory.pitch, zoom: state.cameras.factory.zoom,
          base: state.cameras.factory.base, fov: state.cameras.factory.fov, userChanged: state.cameras.factory.userChanged
        },
        kv: {
          yaw: state.cameras.kv.yaw, pitch: state.cameras.kv.pitch, zoom: state.cameras.kv.zoom,
          base: state.cameras.kv.base, fov: state.cameras.kv.fov, userChanged: state.cameras.kv.userChanged
        }
      },
      heights: { v41: state.heights.v41, v4flash: state.heights.v4flash, v1: state.heights.v1 },
      gb: { v41: state.gb.v41, v4flash: state.gb.v4flash, v1: state.gb.v1 },
      reduced: state.reduced,
      visible: state.visible,
      renderer: state.renderer,
      dpr: state.dpr,
      w: state.w,
      h: state.h,
      stats: { draws: state.stats.draws, frames: state.stats.frames }
    };
  }

  window.Lab3D = {
    version: '1.0',
    setScene: setScene,
    selectStation: selectStation,
    selectTower: selectTower,
    resetView: resetView,
    renderNow: renderNow,
    getState: getState,
    getScreenPoint: getScreenPoint,
    pixelStats: pixelStats,
    expectedGB: expectedGB,
    fmtGB: fmtGB,
    _step: frameForTest
  };

  /* ---------- 初始化 ---------- */

  function moveShotTarget() {
    var targets = $$('.shot-target');
    for (var i = 0; i < targets.length; i += 1) {
      if (targets[i] !== section) targets[i].classList.remove('shot-target');
    }
    section.classList.add('shot-target');
  }

  function init() {
    state.isShot = isShot;

    if (forceNoCanvas) {
      showFallback('nocanvas=1');
      return;
    }

    try {
      g2d = canvas.getContext('2d', { alpha: false, willReadFrequently: true });
    } catch (err) {
      g2d = null;
    }
    if (!g2d) {
      showFallback('Canvas 2D 不可用');
      return;
    }

    state.renderer = 'canvas';
    section.dataset.renderer = 'canvas';
    section.classList.add('is-ready');
    section.classList.remove('is-fallback');

    resize();
    state.narrow = state.w > 0 && state.w < 560;
    if (state.narrow) {
      state.cameras.factory.zoom = 0.72;
      state.cameras.kv.zoom = 0.78;
    }

    observe();

    updateKV();
    seedParticles(isShot ? 42 : 20261217);
    if (isShot) {
      state.t = 2.4;
      moveShotTarget();
      state.scene = params.get('scene') === 'kv' ? 'kv' : 'factory';
      syncSceneUI();
      setRunning(false);
      if (state.scene === 'factory') {
        state.particles.forEach(function (p, idx) { p.x = -7.6 + idx * 1.12; });
      }
      renderNow();
      requestAnimationFrame(function () {
        resize();
        renderNow();
        requestAnimationFrame(function () { resize(); renderNow(); });
      });
    } else {
      syncSceneUI();
      if (state.reduced) setRunning(false);
      bindEvents();
      renderNow();
      if (!state.reduced) kick();
    }

    if (isTest) startSelftest();
  }

  init();
})();