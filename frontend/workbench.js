import {draw} from './data-visual.js';

const $ = id => document.getElementById(id);
const statusNames = {scheduled: '已安排', queued: '候补', held: '留置'};
const reasons = {
  assigned:'通过规则校验', custody_locked:'原单处于保护期', missing_clearance:'签认依据未齐', missed_window:'作业时窗已过',
  requires_evidence:'读数待补查', budget_exhausted:'额度已满', area_limit:'片区额度已满', cohort_limit:'分类额度已满',
  unknown_or_sparse_cohort:'分类样本不足', insufficient_readings:'关键读数缺失', outlying_signals:'多项读数超出历史范围',
  local_baseline_better:'该类使用历史基线', baseline_better:'使用历史基线', holdout_too_small:'回验样本不足',
  replay_regression:'回放大件漏派增多，转待核', bank_interval_untrusted:'本柜回执未通过回验，无可信区间',
  untrusted_interval:'无可信占格区间，转人工',
};
const receiptNames = {self_sufficient:'本柜回执自足', borrowed:'借入邻柜回执', no_compatible_donor:'无相容邻柜，不借',
  pool_too_small:'回执池不足，不借'};
const getReason = value => reasons[value] || (value?.startsWith('channel_exhausted') ? '专用渠道用满' : '按单据保护规则留置');
const format = n => typeof n === 'number' ? new Intl.NumberFormat('zh-CN', {maximumFractionDigits: 2}).format(n) : '—';
let preview, picked, requestCount = 0, detailCount = 0;

function node(tag, text, cls){
  const element = document.createElement(tag);
  if(text != null) element.textContent = text;
  if(cls) element.className = cls;
  return element;
}

async function api(path, options){
  const result = await fetch(path, options);
  const data = await result.json();
  if(!result.ok){
    const messages = {register_changed:'登记台账已有新版本，请重算后复核。', plan_changed:'计划内容已更新，请重算。', nothing_to_publish:'当前计划没有可签发的单据。', invalid_operator:'请填写有效签发人。'};
    throw new Error(messages[data.detail] || (typeof data.detail === 'string' ? data.detail : '服务暂时无法处理此请求。'));
  }
  return data;
}

function filtered(){
  if(!preview) return [];
  return preview.plan.rows.filter(row => $('filter').value === 'all' || $('filter').value === row.status);
}

function renderList(){
  const rows = filtered();
  $('list').replaceChildren();
  if(!rows.length) $('list').append(node('li', '当前筛选下没有单据。', 'empty'));
  for(const row of rows){
    const line = node('li');
    const button = node('button', null, 'ticket');
    button.type = 'button';
    button.dataset.key = row.key;
    button.setAttribute('aria-pressed', String(row.key===picked));
    const identity = node('span', null, 'object');
    identity.append(node('strong', row.key), node('small', row.cohort));
    button.append(identity, node('span', format(row.forecast), 'reading'), node('span', statusNames[row.status], `badge ${row.status}`));
    button.addEventListener('click', () => select(row.key));
    line.append(button);
    $('list').append(line);
  }
  $('shown').textContent = `${rows.length} 张`;
  draw($('plot'), rows, preview, select);
}

function pair(parent, label, value){
  parent.append(node('dt', label), node('dd', value));
}

async function select(key){
  const ticket = preview.plan.rows.find(row => row.key===key);
  if(!ticket) return;
  const serial = ++detailCount;
  picked = key;
  $('detail-key').textContent = key;
  $('detail').setAttribute('aria-busy', 'true');
  for(const button of $('list').querySelectorAll('button')) button.setAttribute('aria-pressed', String(button.dataset.key===key));
  try {
    const data = await api(`/api/tickets/${encodeURIComponent(key)}`);
    if(serial!==detailCount) return;
    const details = node('dl');
    pair(details, '片区 / 分类', `${data.area} · ${data.cohort}`);
    pair(details, statusNames[ticket.status], getReason(ticket.reason));
    pair(details, '作业约束', ticket.rule);
    pair(details, '需求量', `${ticket.demand} · ${ticket.costs.join(' / ')}`);
    pair(details, preview.target, `${format(ticket.forecast)} (${format(ticket.lower)}–${format(ticket.upper)})`);
    pair(details, '距截止', `${format(ticket.remaining_hours)} 小时`);
    pair(details, '单据修订', `R${data.evidence.revision}`);
    if(data.review.fallback) pair(details, '预测依据', getReason(data.review.fallback));
    const source = data.receipt_source;
    if(source){
      pair(details, '回执来源', receiptNames[source.receipt_source] || source.receipt_source);
      if(source.donors?.length) pair(details, '借入邻柜', source.donors.join(' / '));
      if(source.late_receipts) pair(details, '晚到回执', `${source.late_receipts} 条未参与训练和回验`);
      pair(details, '占格区间', source.interval_trusted ? `${format(source.interval[0])}–${format(source.interval[1])}（可信）` : '无可信区间，转人工');
      if(source.replay_pending) pair(details, '回放核对', '同额度下长占大件漏派多于现行派法');
    }
    for(const [label,value] of Object.entries(data.measurements)) pair(details, label, format(value));
    for(const item of data.indicators) pair(details, item.label, `${format(item.value)}${item.uses_imputation ? ' · 含补值' : ''}`);
    const proof = ticket.operational_evidence;
    if(Object.keys(proof.quantities).length) pair(details, proof.name, Object.values(proof.quantities).map(format).join(' / '));
    const biggest = data.estimator.effects[0];
    if(biggest) pair(details, '主要读数影响', `${biggest.signal} ${format(biggest.delta)}`);
    $('detail').replaceChildren(details);
  } catch(error){
    if(serial===detailCount) $('detail').replaceChildren(node('p', error.message));
  } finally {
    if(serial===detailCount) $('detail').setAttribute('aria-busy', 'false');
  }
}

function stats(){
  const {audit} = preview.plan;
  $('scheduled').textContent = audit.counts.scheduled;
  $('queued').textContent = audit.counts.queued;
  $('held').textContent = audit.counts.held;
  $('spent').textContent = `${audit.spent} / ${audit.capacity}`;
  $('version').textContent = `登记 V${preview.version} · 回验 ${preview.backcheck.overall.count} 单`;
  $('csv').href = `/api/plan.csv?budget=${preview.plan.budget}`;
  $('publish').disabled = audit.counts.scheduled===0;
  const review = node('dl');
  pair(review,'误差指标',preview.backcheck.metric);
  pair(review,'模型 / 历史基线',`${format(preview.backcheck.overall.model_loss)} / ${format(preview.backcheck.overall.baseline_loss)}`);
  pair(review,'历史高风险覆盖',`${preview.replay.model.exposed-preview.replay.model.missed} / ${preview.replay.model.exposed}`);
  const trust = preview.plan.bank_trust || {};
  const trustedBanks = Object.values(trust).filter(item => item.trusted).length;
  pair(review,'柜点回执',`${trustedBanks} / ${Object.keys(trust).length} 个柜点有可信占格区间`);
  const guard = preview.replay_guard?.review_cohorts || [];
  if(guard.length) pair(review,'回放大件核对',`${guard.join(' / ')} 单类漏派增多，转待核`);
  preview.channels.forEach((channel,index) => pair(review,channel,`${audit.channels_used[index]} 已用 · ${audit.reserved[index]} 留储 · ${audit.channels_remaining[index]} 余量`));
  const pending = preview.plan.rows.filter(row => row.status === 'held' && (row.reason === 'untrusted_interval' || row.reason === 'replay_regression'));
  const pendingList = node('div', null, 'pending-list');
  pendingList.append(node('h3', `待核 ${pending.length} 张`));
  for(const row of pending){
    const entry = node('div', null, 'pending-row');
    const evidence = row.review_evidence || {};
    entry.append(node('strong', row.key), node('span', receiptNames[evidence.receipt_source] || evidence.receipt_source || '—'),
                 node('span', evidence.interval_trusted ? `区间 ${format(evidence.interval?.[0])}–${format(evidence.interval?.[1])}` : '无可信区间'),
                 node('em', getReason(row.reason)));
    pendingList.append(entry);
  }
  const evidence = node('div');
  evidence.append(review, pendingList);
  $('evidence').replaceChildren(evidence);
}

async function refresh(budget){
  const sequence = ++requestCount;
  ++detailCount;
  $('recalc').disabled = true;
  $('publish').disabled = true;
  $('message').textContent = '正在计算…';
  try {
    const result = await api(`/api/plan?budget=${budget}`);
    if(sequence!==requestCount) return;
    preview = result;
    $('message').textContent = `已按 ${preview.plan.budget} 额度计算`;
    stats();
    renderList();
    const key = filtered().find(row => row.key===picked)?.key || filtered()[0]?.key || preview.plan.rows[0]?.key;
    if(key) await select(key);
  } catch(error){
    if(sequence===requestCount) $('message').textContent = error.message;
  } finally {
    if(sequence===requestCount) $('recalc').disabled = false;
  }
}

$('plan-form').addEventListener('submit', event => {
  event.preventDefault();
  refresh($('budget').value);
});
$('filter').addEventListener('change', () => {
  renderList();
  const rows = filtered();
  if(rows.length && !rows.some(row => row.key===picked)) select(rows[0].key);
});
$('signature').addEventListener('submit', async event => {
  event.preventDefault();
  if(!preview) return;
  const requested = preview;
  $('publish').disabled = true;
  $('recalc').disabled = true;
  $('message').textContent = '正在登记…';
  try {
    const args = {budget: requested.plan.budget, expected_version: requested.version, document: requested.document, operator: $('operator').value.trim()};
    const reply = await api('/api/releases',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(args)});
    const saved = await api(`/api/releases/${reply.version}`);
    const state = await api('/healthz');
    if(saved.release.document!==requested.document) throw new Error('保存结果和预览校验码不一致。');
    preview.version = state.version;
    $('issued').textContent = `${reply.replay ? '已登记版本' : '签发成功'} V${reply.version} · ${reply.item_count} 张`;
    $('message').textContent = '签发记录已核对';
    stats();
  } catch(error){
    $('message').textContent = error.message;
  } finally {
    $('recalc').disabled = false;
    $('publish').disabled = preview.plan.audit.counts.scheduled===0;
  }
});
refresh($('budget').value);
