(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const fmt = (v, d = 1) => Number(v).toFixed(d);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));

  /* =========================================================
     1. Token prediction demo
     ========================================================= */

  const tokenTree = {
    root: {
      prompt: 'DeepSeek V4.1 是一个',
      options: [
        { t: '多模态', p: 0.46, next: 'modal' },
        { t: '开源', p: 0.31, next: 'open' },
        { t: '推理', p: 0.18, next: 'reason' },
        { t: '写作', p: 0.05, next: 'write' }
      ]
    },
    modal: {
      prompt: 'DeepSeek V4.1 是一个多模态',
      options: [
        { t: '模型', p: 0.62, next: 'done' },
        { t: '基座', p: 0.21, next: 'done' },
        { t: '系统', p: 0.11, next: 'done' },
        { t: '助手', p: 0.06, next: 'done' }
      ]
    },
    open: {
      prompt: 'DeepSeek V4.1 是一个开源',
      options: [
        { t: '模型', p: 0.58, next: 'done' },
        { t: '项目', p: 0.22, next: 'done' },
        { t: '模型家族', p: 0.12, next: 'done' },
        { t: '基座', p: 0.08, next: 'done' }
      ]
    },
    reason: {
      prompt: 'DeepSeek V4.1 是一个推理',
      options: [
        { t: '模型', p: 0.66, next: 'done' },
        { t: '系统', p: 0.14, next: 'done' },
        { t: '引擎', p: 0.12, next: 'done' },
        { t: '助手', p: 0.08, next: 'done' }
      ]
    },
    write: {
      prompt: 'DeepSeek V4.1 是一个写作',
      options: [
        { t: '模型', p: 0.54, next: 'done' },
        { t: '助手', p: 0.26, next: 'done' },
        { t: '工具', p: 0.12, next: 'done' },
        { t: '伙伴', p: 0.08, next: 'done' }
      ]
    },
    done: { prompt: '生成结束', options: [] }
  };

  const tokenState = { node: 'root', temp: 0.8 };

  function tempered(options, temp) {
    const inv = 1 / Math.max(0.1, temp);
    const raw = options.map((o) => Math.pow(o.p, inv));
    const sum = raw.reduce((a, b) => a + b, 0);
    return options.map((o, i) => ({ ...o, q: raw[i] / sum }));
  }

  function renderTokens() {
    const node = tokenTree[tokenState.node];
    const promptEl = $('#token-prompt');
    const wrap = $('#token-options');
    if (!node || !promptEl || !wrap) return;

    promptEl.textContent = node.prompt;
    if (!node.options.length) {
      wrap.innerHTML = '<p class="console-end">生成结束。点“重来”再走一遍。</p>';
      return;
    }

    const opts = tempered(node.options, tokenState.temp);
    const top = opts.reduce((best, o, i) => (o.q > opts[best].q ? i : best), 0);
    wrap.innerHTML = opts.map((o, i) => `
      <button class="token-row ${i === top ? 'top' : ''}" data-index="${i}" type="button">
        <span>${esc(o.t)}</span>
        <span class="token-bar"><i style="--p:${(o.q * 100).toFixed(1)}%"></i></span>
        <span class="token-pct">${(o.q * 100).toFixed(0)}%</span>
      </button>
    `).join('');
  }

  function bindTokenDemo() {
    const wrap = $('#token-options');
    const temp = $('#temperature');
    const out = $('#temp-out');
    if (!wrap || !temp) return;

    wrap.addEventListener('click', (e) => {
      const btn = e.target.closest('.token-row');
      if (!btn) return;
      const node = tokenTree[tokenState.node];
      if (!node || !node.options.length) return;
      const idx = Number(btn.dataset.index);
      const choice = node.options[idx];
      if (!choice) return;
      tokenState.node = choice.next;
      tokenState.last = choice.t;
      renderTokens();
    });

    temp.addEventListener('input', () => {
      tokenState.temp = Number(temp.value);
      out.textContent = fmt(tokenState.temp, 1);
      renderTokens();
    });

    $('#token-reset')?.addEventListener('click', () => {
      tokenState.node = 'root';
      renderTokens();
    });

    renderTokens();
  }

  /* =========================================================
     2. Pipeline stepper
     ========================================================= */

  const stageData = {
    pretrain: {
      kicker: '阶段 1 / 预训练',
      title: '把世界读一遍',
      plain: '模型先读 45 万亿个 token 的文本和图片，只练一件事：给定前文，猜下一个 token。语言、常识、代码、世界知识都在这一步进来。',
      points: [
        '45T 多模态 token，文本 : 多模态 = 7 : 1',
        '64K 序列起步，34T token 时扩到 1M',
        'Muon + AdamW，batch 100.6M token'
      ],
      tech: 'V4.1-Flash 从零训练；视觉编码器先在 47B 图文对上做对比预训练，再用 236B token 接一个 4B MoE 做自回归微调。',
      skip: '跳过预训练：模型连句子都写不顺，后面两步无从谈起。',
      visual: [
        { label: '通用文本', w: 62, cls: '' },
        { label: '代码 / 数学', w: 22, cls: 'o' },
        { label: '多模态', w: 12, cls: '' },
        { label: '长文档', w: 4, cls: 'o' }
      ]
    },
    sft: {
      kicker: '阶段 2 / SFT',
      title: '看标准答案',
      plain: '老师写标准答案，模型照着模仿。这一步教它听懂指令、按格式回答、先思考再给结论。',
      points: [
        '高质量指令—回答对',
        '决定“像不像助手”，不决定“做不做对”',
        '报告没有披露 SFT 数据量'
      ],
      tech: 'SFT 之后才是 RL。V4.1 报告明确说后训练没有算法创新，SFT 数据质量比数量更关键。',
      skip: '跳过 SFT：模型会接话，但不听指令，也不会按“先思考再回答”的格式来。',
      visual: [
        { label: '指令', w: 30, cls: '' },
        { label: '标准答案', w: 55, cls: 'o' },
        { label: '格式', w: 15, cls: '' }
      ]
    },
    rl: {
      kicker: '阶段 3 / RL',
      title: '自己做题，按结果调概率',
      plain: '同一道题做一组答案，对答案或跑测试给奖励，组内互相比。比平均好的加分，比平均差的减分。',
      points: [
        '异步 GRPO；可验证奖励',
        '跨 scaffold 联合训练；DSec 百万沙箱',
        '长度惩罚 + 推理努力度 1–100'
      ],
      tech: '训练和 rollout 同卡分时复用，sample-level 调度；对长度偏差和 off-policy 分别做丢弃与掩码。',
      skip: '跳过 RL：会模仿，但不会在难题上试错，容易“看起来像”而不是“做对”。',
      visual: [
        { label: '答对', w: 52, cls: '' },
        { label: '答错', w: 38, cls: 'o' },
        { label: '格式对', w: 10, cls: '' }
      ]
    },
    opd: {
      kicker: '阶段 4 / OPD',
      title: '老师沿着学生的思路补课',
      plain: '学生先自己做，多个老师沿着学生的解题过程逐字纠正。把不同领域专家的能力合并进一个模型。',
      points: [
        '40+ teacher 模型',
        '全词表 on-policy distillation',
        '异步生成；后训练最后一步'
      ],
      tech: 'OPD 不是简单的输出蒸馏：teacher 在 student 自己生成的轨迹上给 token 级分布，学生只学自己会走的路。',
      skip: '跳过 OPD：各领域专家各自很强，但不是一个统一模型，部署成本高。',
      visual: [
        { label: '数学老师', w: 34, cls: '' },
        { label: '代码老师', w: 34, cls: 'o' },
        { label: '写作老师', w: 22, cls: '' },
        { label: '其他', w: 10, cls: 'o' }
      ]
    }
  };

  let currentStage = 'pretrain';
  let skipMode = false;

  function renderStage() {
    const panel = $('#stage-panel');
    if (!panel) return;
    const d = stageData[currentStage];
    panel.innerHTML = `
      <div>
        <p class="kicker">${esc(d.kicker)}</p>
        <h3>${esc(d.title)}</h3>
        <p>${esc(d.plain)}</p>
        <ul class="stage-points">${d.points.map((p) => `<li>${esc(p)}</li>`).join('')}</ul>
        <p class="tech">${esc(d.tech)}</p>
      </div>
      <div class="stage-visual">
        ${d.visual.map((v) => `
          <div class="visual-row">
            <span class="visual-tag">${esc(v.label)}</span>
            <span class="visual-bar ${v.cls}" style="--w:${v.w}%"></span>
            <span>${v.w}%</span>
          </div>
        `).join('')}
      </div>
    `;
  }

  function bindPipeline() {
    $$('.stage').forEach((btn) => {
      btn.addEventListener('click', () => {
        currentStage = btn.dataset.stage;
        $$('.stage').forEach((b) => {
          const active = b === btn;
          b.classList.toggle('active', active);
          b.setAttribute('aria-selected', active ? 'true' : 'false');
        });
        renderStage();
      });
    });

    $('#skip-toggle')?.addEventListener('change', (e) => {
      skipMode = e.target.checked;
      const note = $('#skip-note');
      if (!note) return;
      note.hidden = !skipMode;
      note.textContent = skipMode ? stageData[currentStage].skip : '';
    });

    renderStage();
  }

  /* =========================================================
     3. GRPO playground
     ========================================================= */

  const grpoScenarios = {
    mixed: {
      label: '正常一组',
      correct: [1, 0, 1, 0, 0, 1, 1, 0],
      format: [1, 1, 0, 1, 1, 0, 1, 1],
      len: [180, 90, 240, 60, 120, 200, 150, 100]
    },
    allpass: {
      label: '全对的一组',
      correct: [1, 1, 1, 1, 1, 1, 1, 1],
      format: [1, 1, 1, 1, 1, 1, 1, 1],
      len: [180, 90, 240, 60, 120, 200, 150, 100]
    },
    hack: {
      label: '只看格式分',
      correct: [0, 0, 0, 1, 0, 0, 0, 0],
      format: [1, 1, 1, 0, 1, 1, 1, 1],
      len: [80, 70, 90, 220, 60, 75, 85, 95]
    }
  };

  const grpoState = { scenario: 'mixed', group: 6, answers: [] };

  function buildGrpoGroup() {
    const s = grpoScenarios[grpoState.scenario];
    const n = grpoState.group;
    const rows = [];
    for (let i = 0; i < n; i += 1) {
      const correct = s.correct[i] === 1;
      const format = s.format[i] === 1;
      const reward = grpoState.scenario === 'hack'
        ? (correct ? 1 : 0) + 1.2 * (format ? 1 : 0)
        : (correct ? 1 : 0);
      rows.push({
        id: String.fromCharCode(65 + i),
        correct,
        format,
        len: s.len[i],
        reward
      });
    }
    const mean = rows.reduce((a, r) => a + r.reward, 0) / rows.length;
    rows.forEach((r) => { r.adv = r.reward - mean; });

    const weights = rows.map((r) => Math.exp(0.9 * r.adv));
    const wsum = weights.reduce((a, b) => a + b, 0);
    rows.forEach((r, i) => {
      r.oldP = 1 / rows.length;
      r.newP = weights[i] / wsum;
    });
    grpoState.answers = rows;
    renderGrpo();
  }

  function renderGrpo() {
    const rows = grpoState.answers;
    const grid = $('#answer-grid');
    if (!grid || !rows.length) return;

    grid.innerHTML = rows.map((r) => `
      <div class="answer-card ${r.correct ? 'good' : 'bad'}">
        <div class="a-head">
          <span>答案 ${r.id}</span>
          <span class="a-stamp">${r.correct ? '对' : '错'}</span>
        </div>
        <div class="a-text">${r.correct ? '最终答案正确' : '最终答案错误'}${r.format ? ' · 格式完整' : ' · 格式缺失'}</div>
        <div class="a-meta">
          <span>${r.len} tok</span>
          <span class="a-adv ${r.adv < 0 ? 'neg' : ''}">${r.adv >= 0 ? '+' : ''}${fmt(r.adv, 2)}</span>
        </div>
      </div>
    `).join('');

    renderAdvantageChart(rows);
    renderPolicyChart(rows);
    renderGrpoCallout(rows);
  }

  function renderAdvantageChart(rows) {
    const box = $('#advantage-chart');
    if (!box) return;
    const W = 520, H = 210, pad = 28;
    const baseY = 105;
    const n = rows.length;
    const slot = (W - pad * 2) / n;
    const barW = Math.min(44, slot * 0.62);
    const maxAbs = Math.max(0.2, ...rows.map((r) => Math.abs(r.adv)));
    const scale = 68 / maxAbs;

    let bars = '';
    rows.forEach((r, i) => {
      const x = pad + slot * i + (slot - barW) / 2;
      const h = Math.abs(r.adv) * scale;
      const y = r.adv >= 0 ? baseY - h : baseY;
      const fill = r.adv >= 0 ? '#1f3bff' : '#ff5a1f';
      bars += `<rect x="${x}" y="${y}" width="${barW}" height="${Math.max(1, h)}" fill="${fill}" opacity=".9"/>`;
      bars += `<text x="${x + barW / 2}" y="${r.adv >= 0 ? y - 6 : y + h + 13}" text-anchor="middle" fill="${fill}">${r.adv >= 0 ? '+' : ''}${fmt(r.adv, 2)}</text>`;
      bars += `<text x="${x + barW / 2}" y="${H - 10}" text-anchor="middle" class="bar-label">${r.id}</text>`;
    });

    box.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="组内奖励优势柱状图">
        <line x1="${pad}" y1="${baseY}" x2="${W - pad}" y2="${baseY}" class="axis"/>
        <line x1="${pad}" y1="${baseY}" x2="${pad}" y2="22" class="axis"/>
        <text x="${pad}" y="16" class="bar-label">advantage</text>
        ${bars}
      </svg>
    `;
  }

  function renderPolicyChart(rows) {
    const box = $('#policy-chart');
    if (!box) return;
    const W = 520, H = 210, pad = 28;
    const n = rows.length;
    const slot = (W - pad * 2) / n;
    const barW = Math.min(22, slot * 0.32);
    const maxP = Math.max(0.2, ...rows.map((r) => Math.max(r.oldP, r.newP)));
    const scale = 126 / maxP;
    const baseY = 168;

    let bars = '';
    rows.forEach((r, i) => {
      const cx = pad + slot * i + slot / 2;
      const h1 = r.oldP * scale;
      const h2 = r.newP * scale;
      bars += `<rect x="${cx - barW - 2}" y="${baseY - h1}" width="${barW}" height="${Math.max(1, h1)}" fill="#cfc9ba"/>`;
      bars += `<rect x="${cx + 2}" y="${baseY - h2}" width="${barW}" height="${Math.max(1, h2)}" fill="#1f3bff"/>`;
      bars += `<text x="${cx}" y="${baseY - h2 - 5}" text-anchor="middle" fill="#1f3bff">${(r.newP * 100).toFixed(0)}%</text>`;
      bars += `<text x="${cx}" y="${H - 8}" text-anchor="middle" class="bar-label">${r.id}</text>`;
    });

    box.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="策略概率训练前后对比">
        <line x1="${pad}" y1="${baseY}" x2="${W - pad}" y2="${baseY}" class="axis"/>
        <rect x="${pad}" y="12" width="10" height="10" fill="#cfc9ba"/>
        <text x="${pad + 15}" y="21" class="bar-label">训练前</text>
        <rect x="${pad + 82}" y="12" width="10" height="10" fill="#1f3bff"/>
        <text x="${pad + 97}" y="21" class="bar-label">训练后</text>
        ${bars}
      </svg>
    `;
  }

  function renderGrpoCallout(rows) {
    const box = $('#grpo-callout');
    if (!box) return;
    const pos = rows.filter((r) => r.adv > 0).length;
    const neg = rows.filter((r) => r.adv < 0).length;
    const badPos = rows.filter((r) => !r.correct && r.adv > 0).length;

    if (grpoState.scenario === 'allpass') {
      box.className = 'callout warn';
      box.innerHTML = '<b>全对的一组，梯度是 0。</b> 每个答案的奖励都等于组均值，advantage 全是 0。GRPO 靠“组内有区分度”学习；没有错题，就没有学习信号。';
      return;
    }
    if (grpoState.scenario === 'hack') {
      box.className = 'callout warn';
      box.innerHTML = `<b>这就是 reward hacking。</b> 格式分 1.2 时，${badPos} 个答错但格式漂亮的答案拿到正 advantage，唯一答对的答案反而被压低。奖励一写歪，模型就学会“刷格式”。`;
      return;
    }
    box.className = 'callout ok';
    box.innerHTML = `<b>组内均值就是 baseline。</b> ${pos} 个答案高于均值被推高，${neg} 个低于均值被压低。不需要单独的 critic 模型，但组内必须有对有错，学习信号才强。`;
  }

  function bindGrpo() {
    $('#group-size')?.addEventListener('change', (e) => {
      grpoState.group = Number(e.target.value);
      buildGrpoGroup();
    });
    $('#sample-btn')?.addEventListener('click', () => {
      buildGrpoGroup();
      const btn = $('#sample-btn');
      btn.textContent = '已采样';
      setTimeout(() => { btn.textContent = '采样一组'; }, 900);
    });
    $$('.chip[data-scenario]').forEach((chip) => {
      chip.addEventListener('click', () => {
        grpoState.scenario = chip.dataset.scenario;
        $$('.chip[data-scenario]').forEach((c) => c.classList.toggle('active', c === chip));
        buildGrpoGroup();
      });
    });
    buildGrpoGroup();
  }

  /* =========================================================
     4. Multi-agent simulator
     ========================================================= */

  const teamState = { difficulty: 60, collab: 60, latency: 40, credit: 'team' };

  function teamNumbers() {
    const d = teamState.difficulty / 100;
    const c = teamState.collab / 100;
    const l = teamState.latency / 100;

    const success = clamp(0.15 + 0.55 * (1 - d) + 0.25 * c, 0.05, 0.95);
    const critical = Math.max(0.4, 0.8 + 1.6 * (1 - c) + 0.8 * d);
    const score = Math.max(0, success * 100 + 18 * c - l * critical * 8);

    const raw = {
      lead: 0.25 + 0.10 * c,
      solver: 0.35 + 0.15 * (1 - d),
      checker: 0.45 - 0.45 * (1 - d) + 0.15 * c
    };
    const sum = raw.lead + raw.solver + raw.checker;
    const share = {
      lead: raw.lead / sum,
      solver: raw.solver / sum,
      checker: raw.checker / sum
    };

    const payout = { lead: 1 / 3, solver: 1 / 3, checker: 1 / 3 };
    if (teamState.credit !== 'team') {
      payout.lead = share.lead;
      payout.solver = share.solver;
      payout.checker = share.checker;
    }

    const signal = {};
    Object.keys(share).forEach((k) => {
      if (teamState.credit === 'team') signal[k] = 0;
      else if (teamState.credit === 'contribution') signal[k] = share[k] - 1 / 3;
      else signal[k] = (share[k] - 1 / 3) * 1.5;
    });

    const freeRider = Math.max(0, ...Object.keys(share).map((k) => payout[k] - share[k]));
    return { success, critical, score, share, payout, signal, freeRider };
  }

  function renderTeam() {
    const m = teamNumbers();
    const scoreEl = $('#team-score');
    const timeEl = $('#team-time');
    const freeEl = $('#free-rider');
    if (!scoreEl) return;

    scoreEl.textContent = fmt(m.score, 0);
    timeEl.textContent = fmt(m.critical, 1) + 'h';
    freeEl.textContent = fmt(m.freeRider * 100, 0) + '%';
    freeEl.classList.toggle('warn', m.freeRider > 0.05);

    const roles = [
      { key: 'lead', name: '组长', sub: 'lead' },
      { key: 'solver', name: '写手', sub: 'solver' },
      { key: 'checker', name: '审查', sub: 'checker' }
    ];

    const list = $('#agent-list');
    list.innerHTML = roles.map((r) => {
      const s = m.share[r.key];
      const p = m.payout[r.key];
      const gap = p - s;
      let tag = '正常';
      let tagCls = '';
      if (Math.abs(gap) < 0.035) {
        tag = teamState.credit === 'team' ? '平分' : '对等';
      } else if (gap > 0) {
        tag = '多拿 +' + fmt(gap * 100, 0) + '%';
        tagCls = 'free';
      } else {
        tag = '少拿 ' + fmt(gap * 100, 0) + '%';
      }
      const sig = m.signal[r.key];
      return `
        <div class="agent-row">
          <div class="agent-role">${r.name}<small>${r.sub} · 信号 ${sig >= 0 ? '+' : ''}${fmt(sig, 2)}</small></div>
          <div class="agent-metric">贡献 ${fmt(s * 100, 0)}%<div class="track"><i style="--w:${s * 100}%"></i></div></div>
          <div class="agent-metric pay">奖金 ${fmt(p * 100, 0)}%<div class="track"><i style="--w:${p * 100}%"></i></div></div>
          <div class="agent-tag ${tagCls}">${tag}</div>
        </div>
      `;
    }).join('');

    renderPayoffChart(m, roles);

    const note = $('#credit-note');
    if (note) {
      note.textContent = teamState.credit === 'team' ? '团队平分' : teamState.credit === 'contribution' ? '按贡献分配' : '反事实信号';
    }

    renderStabilityChart();
  }

  function renderPayoffChart(m, roles) {
    const box = $('#payoff-chart');
    if (!box) return;
    const W = 520, H = 175, pad = 30;
    const baseY = 140;
    const slot = (W - pad * 2) / roles.length;
    const barW = 26;
    const maxShare = Math.max(0.34, ...roles.map((r) => Math.max(m.share[r.key], m.payout[r.key])));
    const scale = 108 / maxShare;

    let bars = '';
    roles.forEach((r, i) => {
      const cx = pad + slot * i + slot / 2;
      const hs = m.share[r.key] * scale;
      const hp = m.payout[r.key] * scale;
      bars += `<rect x="${cx - barW - 3}" y="${baseY - hs}" width="${barW}" height="${Math.max(1, hs)}" fill="#cfc9ba"/>`;
      bars += `<rect x="${cx + 3}" y="${baseY - hp}" width="${barW}" height="${Math.max(1, hp)}" fill="#ff5a1f"/>`;
      bars += `<text x="${cx}" y="${H - 14}" text-anchor="middle" class="bar-label">${r.name}</text>`;
    });

    box.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="贡献与奖金对比">
        <line x1="${pad}" y1="${baseY}" x2="${W - pad}" y2="${baseY}" class="axis"/>
        <rect x="${pad}" y="10" width="10" height="10" fill="#cfc9ba"/>
        <text x="${pad + 15}" y="19" class="bar-label">贡献</text>
        <rect x="${pad + 70}" y="10" width="10" height="10" fill="#ff5a1f"/>
        <text x="${pad + 85}" y="19" class="bar-label">奖金</text>
        ${bars}
      </svg>
    `;
  }

  function renderStabilityChart() {
    const box = $('#stability-chart');
    if (!box) return;
    const W = 520, H = 110, pad = 30;
    const baseY = 82;
    const modes = [
      { key: 'team', label: '团队平分', v: 0.82 },
      { key: 'contribution', label: '按贡献', v: 0.46 },
      { key: 'counterfactual', label: '反事实', v: 0.30 }
    ];
    const slot = (W - pad * 2) / modes.length;
    const barW = 64;

    let bars = '';
    modes.forEach((m, i) => {
      const x = pad + slot * i + (slot - barW) / 2;
      const h = m.v * 66;
      const active = m.key === teamState.credit;
      bars += `<rect x="${x}" y="${baseY - h}" width="${barW}" height="${h}" fill="${active ? '#1f3bff' : '#cfc9ba'}"/>`;
      bars += `<text x="${x + barW / 2}" y="${baseY - h - 6}" text-anchor="middle" fill="${active ? '#1f3bff' : '#6b6f7a'}">${fmt(m.v, 2)}</text>`;
      bars += `<text x="${x + barW / 2}" y="${H - 12}" text-anchor="middle" class="bar-label">${m.label}</text>`;
    });

    box.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="不同信用分配的梯度噪声">
        <line x1="${pad}" y1="${baseY}" x2="${W - pad}" y2="${baseY}" class="axis"/>
        <text x="${pad}" y="14" class="bar-label">梯度噪声（越低越稳，示意）</text>
        ${bars}
      </svg>
    `;
  }

  function bindTeam() {
    const bindRange = (id, key, outId) => {
      const el = $('#' + id);
      const out = $('#' + outId);
      if (!el) return;
      el.addEventListener('input', () => {
        teamState[key] = Number(el.value);
        if (out) out.textContent = el.value;
        renderTeam();
      });
    };
    bindRange('difficulty', 'difficulty', 'difficulty-out');
    bindRange('collab', 'collab', 'collab-out');
    bindRange('latency', 'latency', 'latency-out');

    $$('.seg[data-credit]').forEach((seg) => {
      seg.addEventListener('click', () => {
        teamState.credit = seg.dataset.credit;
        $$('.seg[data-credit]').forEach((s) => s.classList.toggle('active', s === seg));
        renderTeam();
      });
    });

    renderTeam();
  }

  /* =========================================================
     5. Architecture explorer
     ========================================================= */

  const archData = {
    ced: {
      title: 'CED：编码器—解码器',
      plain: '40 层 Transformer 拆成 20 层编码器 + 20 层解码器。解码器的全局 KV 不从自己每层算，而是由编码器最后层的隐藏状态投影过来。结果是 prefill 只激活 8B，decode 激活 16B。',
      quote: '“a 40-layer Transformer organized as a 20-layer causal encoder followed by a 20-layer decoder … activate only 8B parameters per token during prefill and 16B during decode.”'
    },
    csa2: {
      title: 'CSA2：压缩稀疏注意力',
      plain: '每一层只做三种事之一：Full 全量、Reindex 重排索引、Reuse 复用上一层。跨层共享主 KV 和索引，深层的索引只在浅层给出的候选池里找，成本不随上下文线性涨。',
      quote: '“each attention layer one of three static modes — Full, Reindex, or Reuse — to share main KV and indexer K across layers … 512 KV entries selected per query.”'
    },
    mhc: {
      title: 'Single-Pass mHC',
      plain: '把普通残差连接换成“流形约束的超连接”，让信号在多层之间传得更稳。训练更稳，模型仍能保持表达力。',
      quote: '“Manifold-Constrained Hyper-Connections (mHC) … strengthen conventional residual connections … Single-Pass mHC with an efficient Mega-mHC kernel.”'
    },
    engram: {
      title: 'Engram：条件记忆',
      plain: '196B 参数的稀疏记忆表，按 token 查表。它不是每 token 都激活，而是像查词典一样按需取用，补世界知识和长尾事实。',
      quote: '“Engram conditional memory (196B parameters, sparsely accessed via token-based lookup).”'
    },
    dspark: {
      title: 'DSpark：投机解码',
      plain: '先让一个半自回归的草稿模型猜几个 token，再用主模型按置信度验证。猜对的直接通过，猜错的回退， decode 更快。',
      quote: '“DSpark speculative decoding (semi-autoregressive draft generation with confidence-scheduled verification).”'
    },
    kv: {
      title: 'FP4 主 KV',
      plain: '主 KV 用 FP4（E2M1）存，每 16 个通道一个 E4M3 scale。每 token 只占 890 字节，约为 V4-Flash 的 1/4、V1 的 1/437。长上下文并发成本主要省在这里。',
      quote: '“FP4 main KV caching (E2M1 format, one E4M3 scale per 16 channels) … reduce the global KV cache footprint to 890 bytes per token.”'
    }
  };

  function renderArch(key) {
    const d = archData[key];
    const panel = $('#arch-panel');
    if (!d || !panel) return;
    panel.innerHTML = `
      <p class="arch-title">${esc(d.title)}</p>
      <p class="arch-plain">${esc(d.plain)}</p>
      <p class="arch-quote">${d.quote}</p>
    `;
    $$('.arch-block').forEach((b) => b.classList.toggle('active', b.dataset.key === key));
  }

  function bindArch() {
    $$('.arch-block').forEach((block) => {
      const activate = () => renderArch(block.dataset.key);
      block.addEventListener('click', activate);
      block.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          activate();
        }
      });
    });
    renderArch('ced');
  }

  /* =========================================================
     6. KV cost calculator
     ========================================================= */

  function fmtBytes(gb) {
    if (gb >= 1000) return fmt(gb / 1000, 1) + ' TB';
    if (gb >= 1) return fmt(gb, 1) + ' GB';
    return fmt(gb * 1000, 0) + ' MB';
  }

  function renderCost() {
    const ctx = Number($('#ctx')?.value || 1048576);
    const conc = Number($('#concurrency')?.value || 64);
    const gb = (890 * ctx * conc) / 1e9;
    const v41 = $('#cost-v41');
    const v4 = $('#cost-v4');
    const v1 = $('#cost-v1');
    if (!v41) return;
    v41.textContent = fmtBytes(gb);
    v4.textContent = fmtBytes(gb * 4);
    v1.textContent = fmtBytes(gb * 437);
  }

  function bindCost() {
    $('#ctx')?.addEventListener('change', renderCost);
    $('#concurrency')?.addEventListener('change', renderCost);
    renderCost();
  }

  /* =========================================================
     7. Quiz
     ========================================================= */

  const quizData = [
    {
      q: 'GRPO 的“组内比较”主要解决什么问题？',
      options: ['省掉单独的 value / critic 模型', '增加上下文长度', '替代 tokenizer'],
      answer: 0,
      why: '同一道题采样一组答案，用组内均值当 baseline，算 advantage。不需要再训练一个 value 模型。'
    },
    {
      q: '多 Agent 训练里的 credit assignment 指的是什么？',
      options: ['给每个 Agent 分配算力', '把团队奖励归因到每个 Agent', '选择通信协议'],
      answer: 1,
      why: '项目成了，奖金怎么分。分错了，干活的人没动力，摸鱼的人拿钱。'
    },
    {
      q: 'V4.1 的 8B / 16B 激活分别对应什么？',
      options: ['prefill / decode', '训练 / 推理', '文本 / 图像'],
      answer: 0,
      why: '编码器-解码器结构让 prefill 只跑 8B，decode 才用到 16B。输入密集的 Agent 场景更省。'
    },
    {
      q: '为什么 890 B/token 的 KV 很重要？',
      options: ['模型文件更小', '长上下文和高并发的显存成本更低', '训练数据更少'],
      answer: 1,
      why: 'KV 按 token 和并发线性增长。1M 上下文、单条序列约 0.89 GB；省 4 倍等于同样显卡多跑 4 倍并发。'
    },
    {
      q: '最小实验里，为什么要按书留出测试集？',
      options: ['防止同一本书的片段泄漏到训练', '让训练数据更多', '提高 tokenizer 速度'],
      answer: 0,
      why: '按片段随机分，会把同一本书的句子同时放进训练和测试，分数虚高。要按整本书留出。'
    }
  ];

  let quizAnswered = 0;
  let quizCorrect = 0;

  function renderQuiz() {
    const list = $('#quiz-list');
    if (!list) return;
    list.innerHTML = quizData.map((item, qi) => `
      <div class="quiz-card" data-q="${qi}">
        <p class="quiz-q"><span>Q${qi + 1}</span>${esc(item.q)}</p>
        <div class="quiz-options">
          ${item.options.map((opt, oi) => `<button class="quiz-opt" type="button" data-q="${qi}" data-o="${oi}">${esc(opt)}</button>`).join('')}
        </div>
        <p class="quiz-explain" id="quiz-explain-${qi}">${esc(item.why)}</p>
      </div>
    `).join('');

    list.addEventListener('click', (e) => {
      const btn = e.target.closest('.quiz-opt');
      if (!btn) return;
      const card = btn.closest('.quiz-card');
      if (card.dataset.done === '1') return;
      card.dataset.done = '1';
      const qi = Number(btn.dataset.q);
      const oi = Number(btn.dataset.o);
      const correct = oi === quizData[qi].answer;

      $$('.quiz-opt', card).forEach((b, i) => {
        b.disabled = true;
        if (i === quizData[qi].answer) b.classList.add('correct');
        else if (i === oi) b.classList.add('wrong');
      });
      const explain = $('#quiz-explain-' + qi);
      if (explain) explain.classList.add('show');

      quizAnswered += 1;
      if (correct) quizCorrect += 1;
      const score = $('#quiz-score');
      if (score) score.textContent = `答对 ${quizCorrect} / ${quizData.length}`;
    });
  }

  /* =========================================================
     8. Scroll reveal + rail
     ========================================================= */

  function bindReveal() {
    const sections = $$('.chapter');
    if (!('IntersectionObserver' in window)) {
      sections.forEach((s) => s.classList.add('in'));
      return;
    }
    const io = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) entry.target.classList.add('in');
      });
    }, { rootMargin: '0px 0px -12% 0px', threshold: 0.05 });
    sections.forEach((s) => io.observe(s));

    if (location.hash) {
      const target = document.getElementById(location.hash.slice(1));
      if (target && target.classList.contains('chapter')) target.classList.add('in');
    }

    const railLinks = $$('.rail a');
    const railIO = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const id = entry.target.id;
        railLinks.forEach((a) => a.classList.toggle('active', a.dataset.rail === id));
      });
    }, { rootMargin: '-40% 0px -55% 0px' });
    sections.forEach((s) => railIO.observe(s));
  }

  /* =========================================================
     9. Screenshot mode (?shot=hero|grpo|team|v41|3d|report|lab)
     ========================================================= */

  function applyShotMode() {
    const params = new URLSearchParams(window.location.search);
    const shot = params.get('shot');
    if (!shot) return;

    const style = document.createElement('style');
    style.textContent = `
      body[data-shot] .topbar,
      body[data-shot] .rail,
      body[data-shot] .footer { display: none !important; }
      body[data-shot] main { width: 100%; padding: 0; }
      body[data-shot] .chapter { display: none !important; padding: 34px 40px; margin: 0; border: 0; opacity: 1; transform: none; }
      body[data-shot] .chapter.shot-target { display: block !important; opacity: 1 !important; transform: none !important; }
      body[data-shot] .hero { min-height: auto; }
      body[data-shot] .hero.shot-target { display: grid !important; grid-template-columns: minmax(0, 1.08fr) minmax(0, 0.92fr); gap: 56px; }
      body[data-shot] .chapter.shot-target { min-height: 100vh; }
    `;
    document.head.appendChild(style);
    document.body.dataset.shot = shot;

    const map = { hero: 'top', grpo: 'grpo', team: 'team', v41: 'v41', '3d': 'lab3d', report: 'report', lab: 'lab' };
    const target = $('#' + (map[shot] || 'top'));
    if (!target) return;
    target.classList.add('shot-target');
  }

  /* =========================================================
     Boot
     ========================================================= */

  function boot() {
    bindTokenDemo();
    bindPipeline();
    bindGrpo();
    bindTeam();
    bindArch();
    bindCost();
    renderQuiz();
    bindReveal();
    applyShotMode();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();