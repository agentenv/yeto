// Live topology of a run with a syncer (page view key topology.diloco, topology_diloco.py).
// Compact 3-column Fleet Map (58% islands stack | 17% non-crossing monotone lane gutter |
// 25% vertically centered Syncer hub), lag-heatcell Fragment Matrix (#syncHero or #topo fallback),
// P-cell freshness strips on island cards, and low-noise Direction 2 hooks (yeto-fabric/R2 fallback,
// shape-free parallel shapes, SSH elastic role switches). V1 non-syncer runs stay in topology.js.
var YetoTopoD=(function(){
"use strict";
var DELAY_S=45,BCAST_WARN_S=90,BCAST_BAD_S=300,ROUND_WARN_S=120;
var H_CARD=96,CARD_GAP=16,PAD_X=12,PAD_Y=12;
var ISLAND_PAL=["var(--i0,#5b8def)","var(--i1,#e08245)","var(--i2,#2db5a3)","var(--i3,#9b7bf0)","var(--i4,#d96b9a)","var(--i5,#c9a23b)","var(--i6,#4bb574)","var(--i7,#4da6c9)"];
var U=null,T=null,D=null,V=null,L=null,C=null,recvAt=0,raf=null,lastTick=null,acc=0;
var bound=false,redrawBound=false,v1Legend=null,fmKey="",showVersions=false,legendOpen=false;

function $(id){return typeof document!=="undefined"&&document&&document.getElementById?document.getElementById(id):null}
function cfgBits(c){return c?[fin(c.tau)?"τ "+c.tau:null,fin(c.T)?"T "+c.T:null,fin(c.lr)?"lr "+sig(c.lr):null]:[]}
function sig(x){return String(Number(x.toPrecision(4)))}
function fin(x){return typeof x==="number"&&isFinite(x)}
function dur(s){return U.dur(s)}
function mb(b){return U.bytes(b)}
function esc(s){return U.esc(s)}
function lr(x){return fin(x)?(x===0?"0":x.toExponential(0)):null}
function kn(v){return !fin(v)?"n/a":v>=1e9?(v/1e9).toFixed(1)+"B":v>=1e6?(v/1e6).toFixed(1)+"M":v>=1e4?(v/1e3).toFixed(1)+"k":v.toFixed(0)}
function now(){return T?T.now+(U.clock()-recvAt)/1000:0}
function spNow(){return T?(T.live?now():T.now):null}
function colors(){var cs=typeof getComputedStyle==="function"?getComputedStyle(document.documentElement):null,o={},g=function(n){return cs&&cs.getPropertyValue?String(cs.getPropertyValue(n)||"").trim():""};
  ["ink","ink2","line","good","warn","bad","traj","wt","delta","bg","accent"].forEach(function(k){o[k]=g("--"+k)});o.wire=g("--topo-wire");return o}
function islandHue(k){if(typeof YetoUI!=="undefined"&&YetoUI&&typeof YetoUI.islandColor==="function")return YetoUI.islandColor(k);return ISLAND_PAL[((k%ISLAND_PAL.length)+ISLAND_PAL.length)%ISLAND_PAL.length]}
function el(tag,attrs,parent,text){return U.el(tag,attrs,parent,text)}
function accent(g,h,fill,x,y){return el("rect",{x:(x||0)+5,y:(y||0)+10,width:3,height:Math.max(6,h-20),rx:1.5,fill:fill},g)}
function shortName(n){return String(n).split("-").slice(-2).join("-")}
function clip(s,n){s=String(s==null?"":s);return s.length>n?s.slice(0,Math.max(1,n-1))+"…":s}
function wrapLines(lines,maxW,n,cw){cw=cw||6.2;var cap=Math.max(8,Math.floor(maxW/cw)),out=[];
  lines.forEach(function(ln){var s=ln[0];
    while(s.length>cap){var cut=s.lastIndexOf(" · ",cap);if(cut<=2)break;out.push([s.slice(0,cut),ln[1]]);s="  "+s.slice(cut+3)}
    out.push([s,ln[1]])});
  if(out.length<=n)return out;
  return lines.slice(0,n)}
function fitText(e,s,maxW,cwOver){s=String(s==null?"":s);if(e._full===s&&e._fitW===maxW)return;e._full=s;e._fitW=maxW;
  e.textContent=s;if(!s||!(maxW>0))return;
  var cls=e.getAttribute&&e.getAttribute("class")||"";
  var cw=cwOver||(/\btpv\b|\btpt\b/.test(cls)?7.2:/\btps\b/.test(cls)?6.6:6.2),len=null;
  try{if(typeof e.getComputedTextLength==="function")len=e.getComputedTextLength()}catch(_){len=null}
  if(!fin(len)||len<=0)len=s.length*cw;
  if(len<=maxW)return;
  var n=Math.max(1,Math.floor(s.length*maxW/len));
  for(var k=0;k<12&&n>1;k++){e.textContent=s.slice(0,n-1)+"…";var l2=null;
    try{if(typeof e.getComputedTextLength==="function")l2=e.getComputedTextLength()}catch(_){l2=null}
    if(!fin(l2)||l2<=0||l2<=maxW)break;n--}
  if(typeof document!=="undefined"&&document.createElementNS&&e.namespaceURI){var t=document.createElementNS(e.namespaceURI,"title");t.textContent=s;e.appendChild(t)}}
function textW(e,cw){var n=null;try{if(typeof e.getComputedTextLength==="function")n=e.getComputedTextLength()}catch(_){n=null}
  return fin(n)&&n>0?n:String(e.textContent||"").length*(cw||6.3)}
function rich(e,parts){e.textContent=parts.map(function(p){return p[0]}).join("");
  if(typeof document!=="undefined"&&typeof document.createElementNS==="function"&&e.namespaceURI)e.innerHTML=parts.map(function(p){return p[1]?'<tspan style="'+p[1]+'">'+esc(p[0])+'</tspan>':esc(p[0])}).join("")}
function setTitle(e,s){if(!e)return;if(e._tip===s)return;e._tip=s;
  if(e._tipEl&&e._tipEl.parentNode)e._tipEl.parentNode.removeChild(e._tipEl);e._tipEl=null;
  if(s&&typeof document!=="undefined"&&document.createElementNS&&e.namespaceURI){var t=document.createElementNS(e.namespaceURI,"title");t.textContent=s;e.appendChild(t);e._tipEl=t}}

// -- reading the view --------------------------------------------------------------
function islandNow(tr){var n=tr.island_now;if(!n)return null;
  return {stopped:["stopped: "+(n.reason||""),"mute"],done:["finished","mute"],down:["down (run down)","mute"],removed:["removed from the fleet","mute"],
    abandoned:["abandoned: "+(n.reason||"given up"),"bad"],failed:["failed: "+(n.reason||"")+(n.detail?" · "+n.detail:""),"bad"],
    moving:[(n.reason||"moving").replace(/^moving to /,"moving → ")+(n.detail&&/^new launch ordering/.test(n.detail)?" · ordering":""),"warn"],starting:[(n.reason||"starting")+(fin(n.incarnation)?" · incarnation "+n.incarnation:""),"warn"]}[n.state]||null}
function straggler(tr){var n=tr.island_now;return (n&&"straggler" in n?n.straggler:tr.straggler)||null}
function trainerState(tr,tn,isl){
  var age=fin(tr.phase_since)?tn-tr.phase_since:null,a=age!=null?" · "+dur(age):"",ph=tr.phase_raw,co=isl&&isl.colocated;
  if(waitingSpare(tr))return ["waiting for a spare node"+(absentWait(tr)?" · counts as absent":fin(tr.spares.since)?" · "+dur(Math.max(0,spNow()-tr.spares.since)):""),"warn"];
  var ow=overdueWord(tr);if(ow&&!tr.live)return [ow+(fin(tr.last_event_ts)?" · no event for "+dur(Math.max(0,spNow()-tr.last_event_ts)):""),"bad"];
  var inow=islandNow(tr);if(inow)return inow;
  if(tr.failure)return["failed: "+tr.failure.metric,"bad"];
  if(sft()){var q=fin(tr.last_event_ts)?dur(tn-tr.last_event_ts)+" ago":"n/a";
    return tr.live?["training · last step "+q,"good"]:tr.status==="done"?["finished","mute"]:tr.status==="stopped"?["stopped or restarting · last step "+q,"mute"]:["no step yet","mute"]}
  if(!tr.live){if(tr.status==="done"||tr.status==="stopped"||tr.finalized)return["finished","mute"];
    return[(tr.status||"lost")+(tr.reason?": "+tr.reason:"")+(fin(tr.last_event_ts)?" · no event for "+dur(tn-tr.last_event_ts):""),"bad"]}
  if(ph==="train")return["training"+a,"good"];
  if(ph==="sync"||ph==="apply"||ph==="drain_bcast"||ph==="drain_pull")return["safe boundary · apply + push","wt"];
  if(ph==="publish")return[isl?"publishing snapshot → rollout":"publishing","wt"];
  if(ph==="generate"){if(!isl)return["waiting for data"+a,age>30?"warn":"mute"];return[co?"offloaded · rollout on the GPU"+a:"idle · waiting for rollout"+a,"mute"]}
  if(ph)return[tr.phase+a,"mute"];
  return[tr.status==="stale"?"quiet":"running",tr.status==="stale"?"bad":"good"]}
// a resident ssh: island with spare nodes (tr.spares: its record's, else its fleet.jsonl events) and its
// nodes' health checks (tr.node_health: the nodes whose newest check is not ok)
var ENDED_NOW=/^(stopped|done|down|removed|failed|abandoned)$/;
function ended(tr){return D.done||!!(tr.island_now&&ENDED_NOW.test(tr.island_now.state))}
function waitingSpare(tr){return !!(tr.spares&&tr.spares.waiting&&!ended(tr))}
function lostNode(tr){return !ended(tr)&&(tr.node_health||[]).some(function(h){return h.verdict==="lost"})}
// a wait past fleet.waiting_absent_after_s (the fleet counts the island absent; it still waits)
function absentWait(tr){return waitingSpare(tr)&&(tr.spares.wait_state||{}).state==="absent"}
// a wait not believed (past --spare-max-wait-s, or no report for an hour): the island reads lost
function overdueWait(tr){var w=(tr.spares||{}).wait_state;return !ended(tr)&&!!w&&w.state!=="absent"?w:null}
// a wait not believed in words, what to act on first, durations against spNow() as everywhere else
function overdueText(w,at){var tn=fin(at)?at:spNow();return w.state==="frozen"?"launcher may be gone · no wait report for "+(fin(w.since)&&fin(tn)?dur(Math.max(0,tn-w.since)):"over an hour"):w.why}
// what the card reads for it: unknown (nobody reports the wait) or lost (past the longest wait)
function overdueWord(tr){var w=overdueWait(tr);return w?(w.state==="frozen"?"unknown":"lost"):null}
// the badge of a lost node (a wait is the card's phase line, not a badge too)
function spareBadge(tr){return lostNode(tr)?["node ✕",C.bad]:null}
// why no spare node (island_spares.Pick.why_none): the skipped nodes and why first (what to act on: a
// lease, a quarantine), then the group, then the placement; any other reason as it is
function whyNoSpare(r){r=String(r||"");var i=r.indexOf("; placement: "),head=i<0?r:r.slice(0,i),place=i<0?"":r.slice(i+13);
  var m=/^(?:fabric group (\S+)|the inventory) has no free healthy spare node(?: \((.*)\))?$/.exec(head);
  if(!m)return r||"no free spare node";
  return (m[2]?m[2]+" · ":"")+"no free spare"+(m[1]?" in "+m[1]:"")+(place?" · placement: "+place:"")}
// a node's health in words: its reasons, else what its verdict means
var VERDICT_WORDS={lost:"health bad in 2 checks in a row",bad_once:"health bad in 1 check",read_failed:"health unread"};
function healthWhy(h){if(h.stale)return "health unread (stale)";if(h.verdict==="read_failed")return "health unread"+(h.reasons.length?" ("+h.reasons[0]+")":"");
  return (h.reasons.length?h.reasons.join("; "):VERDICT_WORDS[h.verdict]||"health check not ok")+(h.verdict==="bad_once"&&h.reasons.length?" · 1 bad check":"")}
// the card's spare / health line: [[text, colour key]] parts (a bad node and why first, then the replacements),
// or null; waiting: why no spare is free; stopped: why the island gave up
function spareNote(tr,tn){var sp=tr.spares,bad=ended(tr)?[]:tr.node_health||[],out=[];
  if(sp&&sp.stopped)return [[sp.stopped,"bad"]];
  var od=overdueWait(tr);if(od)return [[overdueText(od),"bad"]];
  if(waitingSpare(tr))return [[whyNoSpare(sp.reason),"warn"]];
  if(bad.length){var h=bad[0];out.push([h.node+": ",""],[healthWhy(h),h.verdict==="lost"?"bad":"warn"]);
    if(bad.length>1)out.push([" +"+(bad.length-1)+" node"+(bad.length>2?"s":""),""])}
  if(sp&&sp.replacements>0){var l=sp.last||{};
    out.push([(out.length?" · ":"")+"replaced "+sp.replacements+"×"+(l.lost&&l.spare?" · "+l.lost+" → "+l.spare:"")+(fin(sp.last_at)?" · "+dur(Math.max(0,spNow()-sp.last_at))+" ago":""),""])}
  return out.length?out:null}
// rich text cut to maxW (an ellipsis on the part where it ends), the whole line on hover
function fitRich(e,parts,maxW){var full=parts.map(function(p){return p[0]}).join(""),key=full+"|"+parts.map(function(p){return p[1]}).join(",")+"|"+maxW;
  if(e._rich===key)return;e._rich=key;e._full=null;
  var cap=Math.max(8,Math.floor(maxW/6.2)),n=0,out=[];
  for(var i=0;i<parts.length&&n<cap;i++){var t=parts[i][0];if(n+t.length>cap)t=t.slice(0,Math.max(1,cap-n-1))+"…";out.push([t,parts[i][1]?"fill:"+col(parts[i][1]):""]);n+=t.length}
  rich(e,out);
  if(full.length>cap&&typeof document!=="undefined"&&document.createElementNS&&e.namespaceURI){var tt=document.createElementNS(e.namespaceURI,"title");tt.textContent=full;e.appendChild(tt)}}
// the trainer tip's rows of its spare nodes and unhealthy nodes (a 400 px touch page reads them here)
function spareRows(tr){var sp=tr.spares,h="",tn=spNow(),ws=(sp||{}).wait_state;
  (tr.node_health||[]).forEach(function(x){h+=row("node "+x.node,(x.verdict==="lost"?"lost · ":"")+healthWhy(x))});
  if(!sp)return h;
  if(sp.stopped)h+=row("spare nodes",sp.stopped);
  if(sp.waiting||ws)h+=row("waiting for a spare",(fin(sp.since)?dur(Math.max(0,tn-sp.since))+" · ":"")+(sp.reason||"no free spare node"));
  if(ws)h+=row("spare wait",ws.state==="absent"?"counts as absent for the fleet (past fleet.waiting_absent_after_s)":overdueText(ws));
  if(sp.lost&&sp.lost.length)h+=row("lost node(s)",sp.lost.join(", "));
  if(sp.replacements>0){var l=sp.last||{};
    h+=row("last replacement",(l.lost&&l.spare?l.lost+" → "+l.spare:"")+(l.resume_step!=null?" · resumed at step "+l.resume_step:"")+(fin(sp.last_at)?" · "+dur(Math.max(0,tn-sp.last_at))+" ago":""));
    h+=row("replacements",sp.replacements+(fin(sp.window)&&fin(sp.max)?" · "+sp.window+" of at most "+sp.max+" in 24 h":""))}
  if(sp.spare_nodes&&sp.spare_nodes.length)h+=row("other nodes of its pool",sp.spare_nodes.join(", "));
  return h}
function col(k){return{good:C.good,warn:C.warn,bad:C.bad,wt:C.wt,mute:C.ink2,delta:C.delta}[k]||C.ink2}
function shardOf(f){var sh=D.shards;for(var i=0;i<sh.length;i++)if(f>=sh[i].lo&&f<sh[i].hi)return i;return 0}
function lag(tr,f){return (tr.pending||{})[String(f)]||0}
function follow(){return D.kind==="synced_group"&&D.follow}
function sft(){return D.kind==="sft"}
function fleet(){return follow()&&D.fleet?D.fleet:null}
function fisland(tr){var F=fleet();return F?F.islands.filter(function(x){return x.trainer===tr.id})[0]||null:null}
function fpool(name){var F=fleet(),hit=null;if(F)F.islands.forEach(function(x){x.pools.forEach(function(p){if(p.name===name)hit=p})});return hit}
function laneName(tr){return (((D.lanes||{})[tr.id]||{}).substore||"trainer"+tr.id)+"/"}
function snode(id){return (D.sampler_nodes||[]).filter(function(n){return n.id===id})[0]||{id:id}}
function poolCard(p){var ss=(T.samplers||[]).filter(function(s){return p.samplers.indexOf(s.id)>=0}),lv=ss.filter(function(s){return s.live}),f0=ss[0]||{};
  var vs=lv.map(function(s){return s.policy_version}).filter(fin),lg=lv.map(function(s){return s.lag}).filter(fin);
  var st=lv.some(function(s){return s.state==="sampling"})?"sampling":lv.length?(lv[0].state||"starting"):null;
  return{id:p.name,pool:p,ids:p.samplers,source:p.source||null,card:p.card||f0.card||null,precision:p.precision||f0.precision||null,engine:p.engine||f0.engine||null,arch:p.arch||f0.arch||null,
    gpus:f0.gpus||p.gpus||null,live:lv.length>0,state:st,status:p.removed?"removed":!lv.length&&p.released?"released":p.stopped&&!lv.length?"stopped":!lv.length&&p.machines?p.machines:ss.length?(f0.status||"ended"):"not started",
    policy_version:vs.length?Math.max.apply(null,vs):null,lag:lg.length?Math.max.apply(null,lg):null,
    rate_gpm:ss.reduce(function(a,x){return a+(x.rate_gpm||0)},0),n:p.samplers.length,nlive:lv.length}}
function mine(tr){if(fleet()){var fi=fisland(tr);return fi?fi.pools.map(poolCard):[]}
  var ids=((D.lanes||{})[tr.id]||{}).samplers||[];return (T.samplers||[]).filter(function(s){return ids.indexOf(s.id)>=0})}
function fresh(s){if(s.pool){var p=fpool(s.id);return p?poolCard(p):s}return (T.samplers||[]).filter(function(x){return x.id===s.id})[0]||s}

// -- Direction 2 additive readers (strictly optional inside topology.diloco / async.islands; no-op when absent) --
function fmtShape(s){
  if(!s)return null;
  if(typeof s==="string"){var t=s.trim();return t?t.replace(/\s*[,/]\s*/g,"·"):null}
  if(typeof s==="object"){
    if(s.label)return String(s.label);
    var p=[];
    if(fin(s.tp))p.push("TP"+s.tp);
    if(fin(s.pp))p.push("PP"+s.pp);
    if(fin(s.ep))p.push("EP"+s.ep);
    if(fin(s.cp)&&s.cp>1)p.push("CP"+s.cp);
    if(fin(s.dp)&&s.dp>1&&!p.length)p.push("DP"+s.dp);
    return p.length?p.join("·"):null}
  return null}
function asyncIslandOf(id){
  var ai=(V&&V.async&&V.async.islands)||[];
  for(var i=0;i<ai.length;i++)if(String(ai[i].trainer)===String(id)||String(ai[i].island)===String(id))return ai[i];
  return null}
function islandShape(tr){
  if(!tr)return null;
  var s=tr.shape||tr.parallel_shape||tr.layout_shape;
  if(!s&&tr.learner&&tr.learner.shape)s=tr.learner.shape;
  if(!s){var ai=asyncIslandOf(tr.id);if(ai)s=ai.shape||ai.parallel_shape}
  return fmtShape(s)}
function hasHeteroShapes(){
  if(!D)return false;
  if(D.hetero_shapes===true)return true;
  var seen={},cnt=0;
  (D.trainers||[]).forEach(function(tr){var sh=islandShape(tr);if(sh&&!seen[sh]){seen[sh]=1;cnt++}});
  return cnt>1}
function islandTransport(tr){
  if(!tr)return null;
  var tp=tr.transport;
  if(!tp&&D&&D.transport&&D.transport.islands)tp=D.transport.islands[String(tr.id)]||D.transport.islands[tr.id];
  if(!tp){var ai=asyncIslandOf(tr.id);if(ai&&ai.transport)tp=ai.transport}
  if(!tp&&tr.r2_fallback===true)tp={path:"r2_fallback",fallback:true};
  return tp||null}
function isR2Fallback(tr){
  var tp=islandTransport(tr);if(!tp)return false;
  if(tp.fallback===true||tp.r2_fallback===true)return true;
  var p=String(tp.path||tp.active_path||tp.mode||"").toLowerCase();
  return p==="r2_fallback"||p==="r2"||p==="fallback"}
function hasTransportData(){
  if(!D)return false;
  if(D.transport&&((D.transport.events&&D.transport.events.length)||(D.transport.islands&&Object.keys(D.transport.islands).length)))return true;
  return (D.trainers||[]).some(function(tr){return !!islandTransport(tr)})}
function roleSwitchesFor(tr){
  var out=[],seen={};
  function add(ev){if(!ev||typeof ev!=="object")return;var k=(ev.node||"")+"|"+(ev.from||"")+"|"+(ev.to||"")+"|"+(ev.at||ev.ts||"");if(seen[k])return;seen[k]=1;out.push(ev)}
  if(tr){
    if(tr.role_switch)add(tr.role_switch);
    if(Array.isArray(tr.role_switches))tr.role_switches.forEach(add);
    var fi=fisland(tr);
    if(fi)(fi.pools||[]).forEach(function(p){if(p.role_switch)add(p.role_switch);if(Array.isArray(p.role_switches))p.role_switches.forEach(add)});
    var ai=asyncIslandOf(tr.id);
    if(ai&&Array.isArray(ai.role_switches))ai.role_switches.forEach(add)}
  var g=(D&&(D.role_switches||(D.elastic&&D.elastic.role_switches)))||[];
  if(Array.isArray(g))g.forEach(function(ev){if(!tr||ev.island==null||String(ev.island)===String(tr.id)||String(ev.trainer)===String(tr.id))add(ev)});
  return out}
function activeRoleSwitch(tr,tn){
  var sws=roleSwitchesFor(tr),best=null;
  sws.forEach(function(ev){
    var t=fin(ev.at)?ev.at:fin(ev.ts)?ev.ts:null,age=t!=null&&fin(tn)?Math.max(0,tn-t):0;
    if(ev.active===true||t==null||age<=1800){
      if(!best||(t||0)>(best._t||0))best={from:ev.from||"sampler",to:ev.to||"trainer",node:ev.node||null,pool:ev.pool||null,age:t!=null&&fin(tn)?age:null,_t:t||0}}});
  return best}
function allElasticData(){
  var rows=[],events=[],seenE={};
  function addE(ev,iid){if(!ev||typeof ev!=="object")return;var k=(ev.node||"")+"|"+(ev.from||"")+"|"+(ev.to||"")+"|"+(ev.at||ev.ts||"");
    if(seenE[k])return;seenE[k]=1;events.push({node:ev.node||ev.pool||("island "+iid),island:ev.island!=null?ev.island:iid,from:ev.from||"sampler",to:ev.to||"trainer",ts:fin(ev.at)?ev.at:fin(ev.ts)?ev.ts:null,reason:ev.reason||null})}
  var ai=(V&&V.async&&V.async.islands)||[];
  ai.forEach(function(x){
    if(Array.isArray(x.elastic_membership))x.elastic_membership.forEach(function(m){rows.push(m)});
    if(Array.isArray(x.role_switches))x.role_switches.forEach(function(e){addE(e,x.island!=null?x.island:x.trainer)})});
  if(D&&D.elastic&&Array.isArray(D.elastic.membership))D.elastic.membership.forEach(function(m){rows.push(m)});
  if(D&&Array.isArray(D.role_switches))D.role_switches.forEach(function(e){addE(e,e.island)});
  (D&&D.trainers||[]).forEach(function(tr){
    if(tr.role_switch)addE(tr.role_switch,tr.id);
    if(Array.isArray(tr.role_switches))tr.role_switches.forEach(function(e){addE(e,tr.id)});
    var fi=fisland(tr);
    if(fi)(fi.pools||[]).forEach(function(p){if(p.role_switch)addE(p.role_switch,tr.id);if(Array.isArray(p.role_switches))p.role_switches.forEach(function(e){addE(e,tr.id)})})});
  return{rows:rows,events:events}}

// -- compact 3-column proportional layout (P-d) -------------------------------------
// 58% left islands stack (96px height, 16px gap) | 17% lane gutter | 25% centered Syncer hub
function vw(W){return W<640?400:Math.max(1000,Math.min(1680,Math.round(W)))}
function layout(W){
  var narrow=W<640,trs=D.trainers||[],fw=follow(),samp=D.kind==="synced_group"&&!fw?(T.samplers||[]):[],N=Math.max(1,(D.shards||[]).length);
  var VW=vw(W),g={narrow:narrow,VW:VW,VH:0,boxes:[],syn:[],samp:[],store:null,cols:null,stackTop:0,stackBot:0,synTop:0,synBot:0};
  if(!narrow){
    var usable=VW-2*PAD_X;
    var col1W=Math.round(usable*0.58),gutterW=Math.round(usable*0.17),col3W=usable-col1W-gutterW;
    var col1X=PAD_X,gutterX=col1X+col1W,col3X=gutterX+gutterW;
    g.cols={islands:{x:col1X,w:col1W},gutter:{x:gutterX,w:gutterW},syncer:{x:col3X,w:col3W}};
    var nTr=trs.length,stackH=nTr?nTr*H_CARD+(nTr-1)*CARD_GAP:H_CARD;
    var sGap=12,minShH=N===1?128:104;
    var synTotalH=N===1?Math.max(stackH,minShH):Math.max(stackH,N*minShH+(N-1)*sGap);
    var shH=N===1?synTotalH:(synTotalH-(N-1)*sGap)/N;
    var sampH=samp.length?samp.length*44+(samp.length-1)*8:0;
    var innerH=Math.max(stackH,synTotalH,sampH);
    // keep Syncer matched to exact stack height when single shard and >=2 islands (0px void)
    if(N===1&&innerH>synTotalH){synTotalH=innerH;shH=innerH}
    var stackY0=PAD_Y+(innerH-stackH)/2,synY0=PAD_Y+(innerH-synTotalH)/2;
    g.stackTop=stackY0;g.stackBot=stackY0+stackH;g.synTop=synY0;g.synBot=synY0+synTotalH;
    var trX=col1X,trW=col1W;
    if(samp.length){
      var smpW=Math.min(184,Math.round(col1W*0.28)),stW=106,stGap=22;
      var sy0=PAD_Y+(innerH-sampH)/2;
      samp.forEach(function(sp,k){g.samp.push({x:col1X,y:sy0+k*52,w:smpW,h:44,s:sp})});
      var stX=col1X+smpW+stGap,stH=Math.min(innerH,Math.max(96,Math.min(120,stackH)));
      g.store={x:stX,y:PAD_Y+(innerH-stH)/2,w:stW,h:stH,cx:stX+stW/2,cy:PAD_Y+innerH/2};
      trX=stX+stW+stGap;trW=Math.max(240,col1X+col1W-trX)}
    trs.forEach(function(tr,k){
      var y=stackY0+k*(H_CARD+CARD_GAP);
      g.boxes.push({x:trX,y:y,w:trW,h:H_CARD,k:k,tr:tr})});
    for(var s=0;s<N;s++)g.syn.push({x:col3X,y:synY0+s*(shH+sGap),w:col3W,h:shH});
    g.VH=Math.round(PAD_Y+innerH+PAD_Y);
  }else{
    var yN=8,cw=VW-16;
    if(samp.length){
      samp.forEach(function(sp,k){g.samp.push({x:8,y:yN+k*50,w:240,h:44,s:sp})});
      var stH2=Math.max(56,samp.length*50-6);
      g.store={x:260,y:yN,w:132,h:stH2,cx:326,cy:yN+stH2/2};
      yN+=stH2+12}
    g.stackTop=yN;
    trs.forEach(function(tr,k){g.boxes.push({x:8,y:yN,w:cw-12,h:H_CARD,k:k,tr:tr});yN+=H_CARD+12});
    g.stackBot=Math.max(g.stackTop,yN-12);
    g.synTop=yN;
    var synH=N===1?186:148;
    for(var q=0;q<N;q++){g.syn.push({x:8,y:yN,w:cw,h:synH});yN+=synH+12}
    g.synBot=Math.max(g.synTop,yN-12);
    g.VH=Math.round(yN+4)}
  return g}

function shape(){return D.kind+"|"+(D.trainers||[]).map(function(t){return t.id+":"+!!t.island+":"+(islandShape(t)||"")}).join(",")+"|"+(D.shards||[]).length+"|"+
  (D.kind==="synced_group"?(T.samplers||[]).map(function(s){return s.id}).join(","):"")+"|"+D.P+"|"+!!D.follow+
  (D.fleet?"|"+D.fleet.islands.map(function(x){return x.trainer+":"+x.pools.map(function(p){return p.name}).join("+")}).join(","):"")}

// -- build SVG ---------------------------------------------------------------------
function build(host){
  var W=host.clientWidth||1200,g=layout(W),isl=D.kind==="island";
  host.innerHTML="";
  var wrap=document.createElement("div");wrap.className="tpw";host.appendChild(wrap);
  var svg=el("svg",{viewBox:"0 0 "+g.VW+" "+g.VH,role:"img","aria-label":isl?"islands (trainer + in-island rollout) to syncer":sft()?"learner islands to syncer":"samplers to store to trainers to syncer"},wrap);
  var wires=el("g",{"data-layer":"lanes"},svg),nd=el("g",{"data-layer":"nodes"},svg);
  var lay={host:host,svg:svg,g:g,W:W,boxes:[],syn:[],pair:[],samp:[],trunk:[],store:null,shape:shape()};

  // island cards
  D.trainers.forEach(function(tr,k){lay.boxes.push(islandCard(nd,g.boxes[k],tr,k,g.narrow))});
  // syncer hub cards
  g.syn.forEach(function(B,s){lay.syn.push(syncerCard(nd,B,D.shards[s]))});

  // ordered-port monotone Bezier lanes from island i -> Syncer port i (ZERO text on lanes!)
  var nTr=D.trainers.length,N=g.syn.length;
  D.trainers.forEach(function(tr,k){
    var B=g.boxes[k],row=[];
    g.syn.forEach(function(S,s){
      var base,a,b;
      if(!g.narrow){
        var x0=B.x+B.w,x1=S.x,bend=(x1-x0)*0.5;
        var y0=N===1?(B.y+B.h/2):(B.y+B.h*((s+1)/(N+1)));
        var y1;
        if(N===1){
          if(nTr<=1)y1=S.y+S.h/2;
          else{var sc=S.y+S.h/2;y1=y0+(sc-y0)*0.15}
        }else{
          y1=S.y+S.h*((k+1)/(nTr+1));
        }
        base=U.bez([x0,y0],[x0+bend,y0],[x1-bend,y1],[x1,y1],36);
      }else{
        var xr=g.VW-4-k*3,yt=B.y+B.h/2,sx=S.x+S.w*(0.2+0.6*(k/Math.max(1,nTr-1)));
        base=U.poly([[B.x+B.w,yt],[xr,yt],[xr,S.y-5],[sx,S.y-5],[sx,S.y]]);
      }
      a=U.offset(base,-2.4);b=U.offset(base,2.4);
      var ea=el("path",{d:U.dpath(a),"class":"tpwire tpbold","data-lane":"push","data-island":tr.id,"data-shard":s},wires);
      var eb=el("path",{d:U.dpath(b),"class":"tpwire tpbold","data-lane":"bcast","data-island":tr.id,"data-shard":s},wires);
      el("path",{d:U.dpath(base),"class":"tphit","data-td":"pair:"+k+":"+s},wires);
      row.push({push:a,bcast:U.rev(b),e:[ea,eb]});
    });
    lay.pair.push({row:row});
  });

  // non-follow synced_group shared Store & Samplers inside left 58% column (zero lane text)
  if(g.store){
    lay.store=storeCard(nd,g.store);
    g.samp.forEach(function(B,k){
      var sx=B.x+B.w,sy=B.y+B.h/2,ex=g.store.x,ey=g.store.y+g.store.h*((k+1)/(g.samp.length+1)),bend=(ex-sx)*0.5;
      var p=U.bez([sx,sy],[sx+bend,sy],[ex-bend,ey],[ex,ey],24);
      el("path",{d:U.dpath(p),"class":"tpwire"},wires);
      lay.samp.push({lane:p,card:samplerMiniCard(nd,B,B.s,k)})});
    D.trainers.forEach(function(tr,k){
      var B=g.boxes[k],p;
      if(!g.narrow){
        var sx=g.store.x+g.store.w,sy=g.store.y+g.store.h*((k+1)/(nTr+1)),ex=B.x,ey=B.y+B.h/2,bend=(ex-sx)*0.5;
        p=U.bez([sx,sy],[sx+bend,sy],[ex-bend,ey],[ex,ey],24);
      }else{
        p=U.poly([[g.store.cx,g.store.y+g.store.h],[g.store.cx,B.y-4],[B.x+B.w*0.5,B.y-4],[B.x+B.w*0.5,B.y]]);
      }
      var a=U.offset(p,-2.2),b=U.offset(p,2.2);
      el("path",{d:U.dpath(a),"class":"tpwire tpbold"},wires);
      el("path",{d:U.dpath(b),"class":"tpwire tpbold"},wires);
      lay.trunk.push({read:a,up:U.rev(b)})})}

  var cv=document.createElement("canvas");cv.className="tpcv";wrap.appendChild(cv);
  // Fragment Matrix host: #syncHero when present & not SFT; else fallback to #topo
  var syncHero=!sft()?$("syncHero"):null;
  var fmHost=syncHero||host;
  if(syncHero)syncHero.innerHTML="";
  var fm=document.createElement("div");fm.className=syncHero?"blk fmw":"fmw";fm.id="syncMatrix";
  fmHost.appendChild(fm);
  bindMatrixClick(fm);
  lay.cv=cv;lay.ctx=cv.getContext?cv.getContext("2d"):null;lay.fm=fm;lay.fmHost=fmHost;L=lay;fmKey="";fit()}

function fit(){if(!L||!L.svg.getBoundingClientRect)return;var r=L.svg.getBoundingClientRect(),dpr=Math.min(2,(typeof window!=="undefined"&&window.devicePixelRatio)||1);
  if(!(r.width>0&&r.height>0))return;
  L.cv.style.width=r.width+"px";L.cv.style.height=r.height+"px";L.cv.width=Math.max(1,Math.round(r.width*dpr));L.cv.height=Math.max(1,Math.round(r.height*dpr));
  L.scale=r.width/L.g.VW;L.dpr=dpr}

// -- compact 96px island node (<= 3 text lines + docked pool pills + P-cell freshness strip) --
function islandCard(nd,B,tr,k,narrow){
  var w=B.w,h=B.h,hue=islandHue(k),P=D.P||0;
  var g=el("g",{transform:"translate("+B.x+","+B.y+")","class":"tp-island-node","data-td":"trn:"+tr.id,"data-island-id":tr.id,style:"cursor:pointer"},nd);
  var box=el("rect",{width:w,height:h,rx:10,"class":"tpbox"},g);
  accent(g,h,hue);
  var flash=el("rect",{width:w,height:h,rx:10,fill:"none","stroke-width":1.5,opacity:0},g);

  // Line 1 (y=23): Island title + hardware/backend + right-side chips/badge
  var title=el("text",{x:16,y:23,"class":"tpt"},g,"");
  var badge=el("text",{x:w-12,y:23,"text-anchor":"end","class":"tpv"},g,"");
  var outer=el("text",{x:w-12,y:23,"text-anchor":"end","class":"tpm"},g,"");
  // Optional Direction 2 shape chip & R2 fallback chip on Line 1 (hidden when absent)
  var shg=el("g",{display:"none","class":"tp-shape-chip"},g);
  var shr=el("rect",{y:10,height:17,rx:4,fill:"var(--bg)",stroke:"var(--line)"},shg);
  var sht=el("text",{y:22,"text-anchor":"middle","class":"tpm",style:"font-size:10px;fill:var(--ink)"},shg,"");
  var r2g=el("g",{display:"none","class":"tp-r2-badge","data-r2-fallback":"1"},g);
  var r2r=el("rect",{y:10,height:17,rx:4,fill:"var(--warn)","fill-opacity":0.18,stroke:"var(--warn)"},r2g);
  var r2t=el("text",{y:22,"text-anchor":"middle","class":"tpm",style:"font-size:10px;font-weight:600;fill:var(--warn)"},r2g,"");

  // Line 2 (y=47): Status dot + phase + lag/round summary + step
  var dot=el("circle",{cx:20,cy:43,r:3.5},g);
  var ph=el("text",{x:30,y:47,"class":"tps"},g,"");
  var sub2=el("text",{x:w-100,y:47,"text-anchor":"end","class":"tpm"},g,"");
  var step=el("text",{x:w-12,y:47,"text-anchor":"end","class":"tpv"},g,"");

  // Line 3 (y=63..85): Docked pool pills OR spareNote / compact node info (left) + P-cell freshness strip (right)
  var stripW=P>0?(narrow?Math.min(84,Math.max(36,P*8)):Math.min(156,Math.max(48,P*13))):0;
  var stripCells=[];
  var stripG=null;
  if(P>0){
    stripG=el("g",{"data-freshness-strip":tr.id},g);
    var gap=P>24?1:P>12?1.5:2.5,cw=Math.max(1.8,(stripW-(P-1)*gap)/P),sx0=w-12-stripW,sy0=68,sh0=12;
    for(var f=0;f<P;f++){
      var cr=el("rect",{x:(sx0+f*(cw+gap)).toFixed(1),y:sy0,width:Math.max(1.5,cw).toFixed(1),height:sh0,rx:cw<4?0.8:2.5,fill:"var(--line)",stroke:"none","data-frag":f},stripG);
      stripCells.push(cr)}}
  var left3Max=Math.max(60,w-28-(stripW?stripW+12:0));
  var l3=el("text",{x:16,y:78,"class":"tpm"},g,"");
  var pillsG=el("g",{"class":"tp-pools-dock"},g);

  return{g:g,box:box,flash:flash,B:B,w:w,h:h,hue:hue,title:title,badge:badge,outer:outer,
    shg:shg,shr:shr,sht:sht,r2g:r2g,r2r:r2r,r2t:r2t,
    dot:dot,ph:ph,sub2:sub2,step:step,l3:l3,pillsG:pillsG,stripCells:stripCells,left3Max:left3Max,
    pillsKey:"",narrow:narrow}}

function islandTitleText(tr,narrow){
  if(sft()){var ln=tr.learner||{};return ["Island "+tr.id,"Learner "+tr.id+(tr.name?" · "+tr.name:""),!narrow&&ln.layout?ln.layout:null].filter(Boolean).join(" · ")}
  var fi=fleet()?fisland(tr):null;
  var nm=fi&&fi.name?fi.name:tr.name?(fleet()?shortName(tr.name):tr.name):null;
  var hw=fin(tr.gpus)&&tr.gpu?tr.gpus+" × "+tr.gpu:(tr.gpu||(fi&&fi.gpu)||null);
  var pl=tr.island&&tr.island.placement&&!narrow?tr.island.placement:null;
  var bk=tr.backend||(D.kind==="island"&&!narrow?"Megatron":null);
  // Keep backend suffix (" · verl") at the end when backend is declared so hardware + backend read cleanly
  return ["Island "+tr.id,nm,hw,pl,bk].filter(Boolean).join(" · ")}

function renderDockedPills(o,tr,ms,tn){
  var rs=activeRoleSwitch(tr,tn);
  var key=ms.map(function(s){var x=fresh(s);return x.id+":"+(x.live?1:0)+":"+(x.state||x.status)+":"+(x.policy_version!=null?x.policy_version:"")+(x.lag||0)+":"+(x.source||"")}).join("|")+"|"+(rs?rs.from+">"+rs.to+":"+(rs.age!=null?Math.round(rs.age/60):""):"")+"|"+o.left3Max;
  if(o.pillsKey===key)return;o.pillsKey=key;
  o.pillsG.innerHTML="";
  var maxX=16+o.left3Max,cx=16,py=63,ph=22,gap=6;
  var rsW=0,rsLabel="";
  if(rs){rsLabel=rs.from+" → "+rs.to+(rs.age!=null?" · "+dur(rs.age):"");rsW=Math.min(180,rsLabel.length*6.1+18)}
  var poolMaxX=rs?maxX-rsW-gap:maxX;
  var shown=0,totalAvail=poolMaxX-cx;
  for(var i=0;i<ms.length;i++){
    var s=fresh(ms[i]);
    var srcTag=s.pool&&s.source?(s.source==="miles"?"MILES NATIVE":"EXTERNAL POOL"):null;
    var hwBits=[s.card,s.precision,s.engine].filter(Boolean).join("·");
    var leftTxt=[srcTag,s.id,hwBits&&hwBits!==s.id?hwBits:null].filter(Boolean).join(" · ");
    var rightTxt=s.live?(fin(s.policy_version)?"v"+s.policy_version+(s.lag>0?" −"+s.lag:""):"up"):
      (s.pool&&s.n>0&&!s.pool.released&&!s.pool.stopped&&!s.pool.removed&&!s.pool.machines?(s.status||"ended")+" · "+s.nlive+"/"+s.n+" up":(s.status||"ended"));
    var rem=ms.length-i-1,reserveMore=rem>0?48:0;
    var avail=poolMaxX-cx-reserveMore;
    if(avail<72&&shown>0)break;
    var rightW=Math.round(rightTxt.length*5.6+8);
    var fairW=rem>0?Math.max(100,Math.floor((totalAvail-gap*(ms.length-1))/ms.length)):avail;
    var wantW=Math.round(leftTxt.length*5.5+rightW+28);
    var pw=Math.min(avail,rem>0?Math.min(fairW,wantW):wantW);
    if(cx+pw>poolMaxX&&shown>0)break;
    var pg=el("g",{transform:"translate("+cx+","+py+")","class":"tp-pool-pill","data-td":"smp:"+s.id},o.pillsG);
    var gone=s.pool&&s.pool.removed,dim=s.pool&&(s.pool.removed||s.pool.stopped)&&!s.live;
    if(dim)pg.setAttribute("opacity","0.58");
    var dc=s.live?(gone?C.warn:s.state==="sampling"?C.good:s.state==="waiting"?C.warn:C.wt):C.ink2;
    el("rect",{width:pw,height:ph,rx:6,fill:o.hue,"fill-opacity":0.10,stroke:o.hue,"stroke-opacity":0.45,"stroke-width":1},pg);
    el("circle",{cx:10,cy:ph/2,r:3,fill:dc},pg);
    var pt=el("text",{x:18,y:15,"class":"tpm",style:"font-size:10px;fill:var(--ink)"},pg,"");
    fitText(pt,leftTxt,Math.max(24,pw-24-rightW),5.5);
    var stCol=s.live?(s.lag>=2?C.bad:s.lag===1?C.warn:C.ink2):(s.status==="replacing"||s.status==="waiting for capacity"?C.warn:C.ink2);
    el("text",{x:pw-7,y:15,"text-anchor":"end","class":"tpm",style:"font-size:10px;font-weight:600;fill:"+stCol},pg,rightTxt);
    cx+=pw+gap;shown++;
  }
  if(shown<ms.length){
    var hiddenPools=ms.slice(shown).map(fresh);
    var more="+"+(ms.length-shown)+" pool"+(ms.length-shown>1?"s":""),mw=Math.min(Math.max(44,poolMaxX-cx),more.length*6.0+14);
    if(mw>=36){
      var mg=el("g",{transform:"translate("+cx+","+py+")","class":"tp-pool-more","data-td":"smpmore:"+tr.id+":"+shown},o.pillsG);
      el("rect",{width:mw,height:ph,rx:6,fill:"var(--bg)",stroke:"var(--line)"},mg);
      el("text",{x:mw/2,y:15,"text-anchor":"middle","class":"tpm",style:"font-size:10px"},mg,more);
      setTitle(mg,hiddenPools.map(function(hp){
        var srcL=hp.pool&&hp.source?(hp.source==="miles"?"Miles native":"external pool"):null;
        return [hp.id,hp.pool&&hp.pool.provider,srcL,[hp.card,hp.precision,hp.engine].filter(Boolean).join(" · ")].filter(Boolean).join(" · ");
      }).join("\n"));
      cx+=mw+gap}}
  if(rs&&rsW>0){
    var rg=el("g",{transform:"translate("+Math.min(cx,maxX-rsW)+","+py+")","class":"tp-role-switch-pill","data-role-switch":"1"},o.pillsG);
    el("rect",{width:rsW,height:ph,rx:6,fill:"var(--accent,#4c8bf5)","fill-opacity":0.16,stroke:"var(--accent,#4c8bf5)","stroke-width":1},rg);
    var rt=el("text",{x:rsW/2,y:15,"text-anchor":"middle","class":"tpm",style:"font-size:10px;font-weight:600;fill:var(--accent,#4c8bf5)"},rg,"");
    fitText(rt,rsLabel,rsW-10,5.8);
    setTitle(rg,"Elastic role switch: "+rsLabel+(rs.node?" ("+rs.node+")":""))}}

function syncerCard(nd,B,sh){
  var g=el("g",{transform:"translate("+B.x+","+B.y+")","data-td":"syn:"+sh.index,"class":"tp-syncer-hub"},nd),w=B.w,h=B.h,N=D.shards.length;
  var box=el("rect",{width:w,height:h,rx:10,"class":"tpbox"},g);accent(g,h,"var(--ink2)");
  el("text",{x:14,y:22,"class":"tpt"},g,N>1?"Syncer shard "+sh.index+" · fragments "+sh.lo+"–"+(sh.hi-1):"Syncer");
  fitText(el("text",{x:14,y:37,"class":"tpm",style:"font-size:10px"},g,""),(N>1?"steps t ≡ "+(sh.index+1)+" (mod "+N+") · ":"")+["P "+(fin(D.P)?D.P:"—"),D.quorum!=null?"quorum "+D.quorum+"/"+D.M:"M "+D.M,D.H?(D.H_exact?"H ":"H ≤ ")+D.H:null].concat(cfgBits(D.config)).filter(Boolean).join(" · "),w-24,5.5);
  var o={g:g,box:box,sh:sh,lw:w-24,w:w,h:h};
  o.roster=el("text",{x:w-10,y:22,"text-anchor":"end","class":"tpv"},g,"");
  o.step=el("text",{x:14,y:64,"class":"tpbig2",style:"font-size:18px"},g,"");o.of=el("text",{x:w-10,y:64,"text-anchor":"end","class":"tpm",style:"font-size:10px"},g,"");
  el("rect",{x:14,y:73,width:w-24,height:4,rx:2,fill:"var(--line)"},g);o.barf=el("rect",{x:14,y:73,width:0,height:4,rx:2,fill:"var(--wt)"},g);o.barW=w-24;
  o.dot=el("circle",{cx:18,cy:91,r:3.5},g);o.st=el("text",{x:27,y:95,"class":"tps"},g,"");
  var maxLines=Math.max(0,Math.floor((h-36-108)/15));
  o.ln=[];for(var i=0;i<maxLines;i++)o.ln.push(el("text",{x:14,y:114+i*15,"class":"tpm",style:"font-size:10px"},g,""));
  var n=sh.hi-sh.lo,sy=h-28;o.cells=[];
  if(n>0&&h>=120){
    var gap=n>16?1:3,cw=Math.min(36,(w-24-(n-1)*gap)/Math.max(n,1));
    for(var f=sh.lo;f<sh.hi;f++){var cx=14+(f-sh.lo)*(cw+gap);
      o.cells.push({r:el("rect",{x:cx,y:sy,width:Math.max(2,cw),height:18,rx:cw<8?1:4,fill:"var(--bg)",stroke:"var(--line)"},g),
        t:el("text",{x:cx+cw/2,y:sy+12.5,"text-anchor":"middle","class":"tpm",style:"font-size:9px",display:cw<28?"none":"inline"},g,"")})}}
  return o}

function samplerMiniCard(nd,B,s,k){
  var g=el("g",{transform:"translate("+B.x+","+B.y+")","data-td":"smp:"+s.id},nd);
  el("rect",{width:B.w,height:B.h,rx:8,"class":"tpbox"},g);accent(g,B.h,islandHue(k));
  el("text",{x:14,y:17,"class":"tpt",style:"font-size:11.5px"},g,clip([s.card,s.precision,s.engine].filter(Boolean).join(" · ")||s.id,Math.floor((B.w-48)/6.5)));
  return{ver:el("text",{x:B.w-8,y:17,"text-anchor":"end","class":"tpv",style:"font-size:11px"},g,""),
    dot:el("circle",{cx:17,cy:33,r:3},g),st:el("text",{x:24,y:36,"class":"tpm"},g,""),
    rate:el("text",{x:B.w-8,y:36,"text-anchor":"end","class":"tpm"},g,""),g:g,s:s,w:B.w}}

function storeCard(nd,B){
  var g=el("g",{transform:"translate("+B.x+","+B.y+")","data-td":"store"},nd);
  el("rect",{width:B.w,height:B.h,rx:10,"class":"tpbox"},g);
  el("text",{x:B.w/2,y:24,"text-anchor":"middle","class":"tpt"},g,"Store");
  var lat=el("text",{x:B.w/2,y:44,"text-anchor":"middle","class":"tpv tpwtc",style:"font-size:11.5px"},g,"");
  var info=el("text",{x:B.w/2,y:62,"text-anchor":"middle","class":"tpm",style:"font-size:10px"},g,"");
  var pub=el("text",{x:B.w/2,y:78,"text-anchor":"middle","class":"tpm tpwtc",style:"font-size:9.5px"},g,"");
  return{lat:lat,info:info,pub:pub,w:B.w}}

// -- paint (4 Hz) ------------------------------------------------------------------
function lane(e,k,w){var c={delta:C.delta,wt:C.wt,warn:C.warn,bad:C.bad}[k];
  e.style.stroke=c||"";e.style.strokeDasharray=k==="warn"?"6 4":"";e.setAttribute("opacity",c?0.9:0.75);
  if(fin(w))e.style.strokeWidth=w.toFixed(1)}
function active(kk,iid,sh,td){return T.live&&D.flows.some(function(f){return f.k===kk&&f.i===iid&&(sh==null||f.sh===sh)&&f.t0<=td&&Math.max(f.t1,f.t0+1.3)>=td})}
function laneWidth(tr){
  var b=(tr.last_push&&fin(tr.last_push.bytes))?tr.last_push.bytes:(tr.last_bcast&&fin(tr.last_bcast.bytes))?tr.last_bcast.bytes:0;
  return b>0?Math.max(1.8,Math.min(3.4,1.6+Math.log10(Math.max(1,b/1e6))*0.5)):2.2}

function paint(){
  var tn=now(),td=tn-DELAY_S;
  D.trainers.forEach(function(tr,k){
    var o=L.boxes[k],st=trainerState(tr,tn,tr.island),c=col(st[1]);
    var dead=!tr.live&&!(tr.status==="done"||tr.status==="stopped"||tr.finalized||D.done)&&!(tr.island_now&&/^(moving|starting)$/.test(tr.island_now.state))&&!waitingSpare(tr);
    // Line 1 right-to-left stack (guaranteed zero overlap)
    var rx=o.w-12;
    var badgeTxt=tr.failure?(/hash/.test(tr.failure.metric)?"hash ✕":/lr/.test(tr.failure.metric)?"lr 0":"failed"):tr.lr_zero&&tr.live?"lr 0":dead?(overdueWord(tr)||"lost"):tr.syncer_link&&tr.syncer_link.state==="disconnected"&&!D.done&&!(tr.island_now&&/^(moving|starting)$/.test(tr.island_now.state))?"link ✕":"";
    var badgeCol=C.bad;
    if(!badgeTxt&&tr.live&&straggler(tr)&&!D.done){badgeTxt="straggler";badgeCol=C.warn}
    var sb=spareBadge(tr);if(sb&&!/^(failed|hash ✕|lr 0)$/.test(badgeTxt)){badgeTxt=sb[0];badgeCol=sb[1]}
    o.badge.textContent=badgeTxt;o.badge.style.fill=badgeCol;
    if(badgeTxt){o.badge.setAttribute("x",rx);rx-=textW(o.badge,7.3)+8}

    // Direction 2: R2 fallback badge (silent when healthy; clear text when hidden)
    var r2=isR2Fallback(tr);
    if(r2){
      var r2w=74;o.r2g.setAttribute("display","inline");
      o.r2r.setAttribute("x",rx-r2w);o.r2r.setAttribute("width",r2w);o.r2t.setAttribute("x",rx-r2w/2);o.r2t.textContent="R2 fallback";
      rx-=r2w+6;
    }else{o.r2g.setAttribute("display","none");o.r2t.textContent=""}

    // Direction 2: shape-free parallel shape chip (TP·PP·EP)
    var shTxt=islandShape(tr);
    if(shTxt){
      var shw=Math.max(52,Math.round(shTxt.length*6.3+14));o.shg.setAttribute("display","inline");
      o.shr.setAttribute("x",rx-shw);o.shr.setAttribute("width",shw);o.sht.setAttribute("x",rx-shw/2);o.sht.textContent=shTxt;
      rx-=shw+6;
    }else{o.shg.setAttribute("display","none");o.sht.textContent=""}

    // Outer sweep (only when space remains)
    var outTxt=fin(tr.outer)?(L.W<640?"sweep ":"outer sweep ")+tr.outer:"";
    if(outTxt&&rx-16>190){o.outer.textContent=outTxt;o.outer.setAttribute("x",rx);rx-=textW(o.outer,6.2)+8}
    else o.outer.textContent="";
    fitText(o.title,islandTitleText(tr,o.narrow),Math.max(70,rx-16));

    // Card border / dim state
    o.box.style.stroke=dead||tr.failure?C.bad:"";
    o.box.style.strokeDasharray=dead?"5 4":"";
    o.g.setAttribute("opacity",dead?0.6:1);
    var ap=fin(tr.apply_ts)&&T.live&&td-tr.apply_ts>=0&&td-tr.apply_ts<3;
    o.flash.style.stroke=C.wt;o.flash.setAttribute("opacity",ap?0.9:0);

    // Line 2: status dot + phase (left) | sub2 (middle-right) | step (far right)
    o.step.textContent=(fin(tr.step)?"step "+tr.step:fleet()?"not trained yet":"step —")+(sft()&&fin(tr.steps_total)?" / "+tr.steps_total:"");
    var rx2=o.w-12-textW(o.step,7.3)-10;
    var sub2Txt="",sub2Col=C.ink2;
    if(D.kind==="island"&&tr.island){
      var ri=tr.island;
      sub2Txt=(fin(ri.round)?"round "+ri.round:"round —")+(fin(ri.engines)?" · "+ri.engines+" engine"+(ri.engines>1?"s":""):"");
    }else if(sft()){
      var ln0=tr.learner||{};
      sub2Txt=[fin(ln0.loss)?"loss "+ln0.loss.toFixed(4):null,fin(ln0.tps)?kn(ln0.tps)+" tok/s":null].filter(Boolean).join(" · ");
    }else{
      var parts2=[];
      if(follow())parts2.push(laneName(tr));
      if(tr.pending_n&&!D.done){
        var old0=fin(tr.pending_oldest_ts)?tn-tr.pending_oldest_ts:0;
        parts2.push(tr.pending_n+" frag"+(tr.pending_n>1?"s":"")+" behind");
        sub2Col=tr.live&&old0>BCAST_BAD_S?C.bad:tr.live&&old0>BCAST_WARN_S?C.warn:C.ink2}
      sub2Txt=parts2.join(" · ");
    }
    if(sub2Txt&&rx2-30>130){
      o.sub2.setAttribute("x",rx2);o.sub2.style.fill=sub2Col;
      fitText(o.sub2,sub2Txt,Math.min(180,(rx2-30)*0.45));
      rx2-=textW(o.sub2,6.2)+10;
    }else o.sub2.textContent="";
    fitText(o.ph,st[0],Math.max(60,rx2-30));
    o.ph.style.fill=st[1]==="good"?C.ink:c;o.dot.setAttribute("fill",c);

    // Line 3: spareNote (priority) OR docked pool pills OR compact node summary + P-cell mini freshness strip
    var sn=spareNote(tr,tn),ms=follow()?mine(tr):[];
    if(sn){
      o.pillsG.setAttribute("display","none");o.l3.setAttribute("display","inline");
      fitRich(o.l3,sn,o.left3Max);
    }else if(ms.length||activeRoleSwitch(tr,tn)){
      o.l3.setAttribute("display","none");o.l3.textContent="";o.l3._full=null;o.l3._rich=null;
      o.pillsG.setAttribute("display","inline");
      renderDockedPills(o,tr,ms,tn);
    }else{
      o.pillsG.setAttribute("display","none");o.l3.setAttribute("display","inline");o.l3._rich=null;
      var line3="";
      if(D.kind==="island"){
        var n0=(tr.nodes||[])[0],ri2=tr.island||{};
        var roles=n0&&n0.roles&&n0.roles.length?n0.roles.map(function(r){return r+(n0.inferred?"*":"")}).join(" "):"";
        line3=[n0?n0.id+" · "+(n0.machine||"—")+(n0.incarnation>1?" #"+n0.incarnation:""):null,
          roles||null,
          fin(ri2.groups)?ri2.groups+" grp/rnd":null,
          ri2.served?"serving v"+ri2.served.v:null].filter(Boolean).join(" · ");
      }else if(sft()){
        var sn0=(tr.nodes||[])[0];
        line3=[sn0?sn0.id+" · "+(sn0.machine||"—"):null,sn0&&fin(sn0.gpus)?"card ×"+sn0.gpus:null,
          (tr.nodes||[]).length>1?(tr.nodes.length+" nodes"):null].filter(Boolean).join(" · ");
      }else{
        var gn0=(tr.nodes||[])[0];
        line3=[gn0?gn0.id+" · "+(gn0.machine||"—"):null,
          tr.pending_n&&D.done?tr.pending_n+" merged → final cut":tr.pending_n?tr.pending_n+" BCAST pending":"all synced"].filter(Boolean).join(" · ");
      }
      fitText(o.l3,line3,o.left3Max);
    }

    // P-cell mini freshness strip
    var off=!tr.live&&!(tr.status==="done"||tr.finalized);
    o.stripCells.forEach(function(cr,f){
      var lg=D.done?0:lag(tr,f),pushed=(tr.pushed||{})[String(f)]!=null,v=tr.versions?tr.versions[f]:null,stk=D.stuck.indexOf(f)>=0;
      var fill=off?"var(--line)":stk||lg>=2?C.bad:lg===1?C.warn:fin(v)?C.good:"var(--line)";
      var op=off?0.35:stk||lg>=1?0.85:fin(v)?0.38:0.25;
      cr.setAttribute("fill",fill);cr.setAttribute("fill-opacity",op);
      cr.setAttribute("stroke",pushed?C.delta:"none");cr.setAttribute("stroke-width",pushed?"1.4":"0");
      setTitle(cr,"f"+f+": "+(fin(v)?"v"+v:"—")+(lg?" (lag "+lg+")":" (synced)")+(pushed?" · PUSH in flight":""));
    });

    // Lanes to Syncer shards (ZERO text on lanes; neutral by default, dashed amber ONLY if blocked/R2 fallback, red if failed)
    var pr=L.pair[k],failP=dead||(tr.failure&&/lr/.test(tr.failure.metric))||(tr.live&&tr.lr_zero),failB=dead||(tr.failure&&/hash/.test(tr.failure.metric));
    var old=fin(tr.pending_oldest_ts)?tn-tr.pending_oldest_ts:0,lw=laneWidth(tr);
    var r2f=isR2Fallback(tr);
    pr.row.forEach(function(ln,s){
      var blockedP=D.rounds.some(function(r){return r.shard===s&&r.blocked&&r.missing.indexOf(tr.id)>=0});
      var blockedB=!sft()&&tr.live&&old>BCAST_BAD_S&&Object.keys(tr.pending||{}).some(function(f){return shardOf(+f)===s});
      lane(ln.e[0],failP?"bad":(blockedP||r2f)?"warn":active("p",tr.id,s,td)?"delta":"",lw);
      lane(ln.e[1],failB?"bad":(blockedB||r2f)?"warn":active("b",tr.id,s,td)?"wt":"",lw);
      if(r2f){ln.e[0].setAttribute("data-transport","r2_fallback");ln.e[1].setAttribute("data-transport","r2_fallback")}
      else{ln.e[0].removeAttribute("data-transport");ln.e[1].removeAttribute("data-transport")}
    });
  });

  // Syncer hub(s)
  var notape=D.syncer_tape===false,inf=D.inferred_versions,infMax=inf&&inf.length?Math.max.apply(null,inf):null;
  L.syn.forEach(function(o,s){
    var sh=D.shards[s],mineR=D.rounds.filter(function(r){return r.shard===s}),st=sh.state,last=sh.last;
    var num=notape?(fin(infMax)?"≥ "+infMax:"—"):sh.step,sw=D.P&&!notape?Math.floor(Math.max(0,sh.step-1)/D.P)+1:null;
    var ofs=(fin(D.total_steps)?"of "+D.total_steps+" · ":"")+(notape?"merges not visible":sh.merges+" merges"),key=num+"|"+ofs+"|"+sw+"|"+L.W;
    if(o._k!==key){o._k=key;var forms=L.W<640?[["","sweep "]]:[["global ","in sweep "],["","in sweep "],["","sweep "]];
      for(var fi=0;fi<forms.length;fi++){var pre=forms[fi][0],big="step "+num;
        rich(o.step,pre?[[pre,"font-size:10.5px;font-weight:400;fill:var(--ink2)"],[big,""]]:[[big,""]]);
        o.of.textContent=ofs+(sw?" · "+forms[fi][1]+sw:"");
        var sw0=null;try{if(typeof o.step.getComputedTextLength==="function")sw0=o.step.getComputedTextLength()}catch(_){sw0=null}
        if(!fin(sw0)||sw0<=0)sw0=pre.length*5.8+big.length*10.5;
        if(fi===forms.length-1||14+sw0+10+textW(o.of,5.5)<=o.w-10)break}}
    o.barf.setAttribute("width",D.P?(o.barW*(((sh.step-1)%D.P+1)/D.P)).toFixed(1):0);
    o.roster.textContent=D.done?"run done · roster "+D.M:"roster "+D.roster+"/"+D.M;
    o.roster.style.fill=D.done?C.ink2:D.roster<D.M?(D.roster+(D.roster_spare||0)>=D.M?C.warn:C.bad):C.good;
    var c=st==="done"?C.ink2:st==="waiting for quorum"?(sh.attempt_max>1?C.bad:C.warn):st==="merging"?C.wt:st==="gathering"?C.good:C.ink2;
    var allEnd=mineR.length&&mineR.every(function(r){return r.ended});
    fitText(o.st,(st==="done"?"done (final cut)":st==="stale"?"stale: no trainer up":st)+(allEnd?" · "+mineR.length+" unmerged at the end":st==="done"&&!mineR.length?"":" · in flight "+mineR.length)+(D.behind&&D.syncer_tape!==false?" · syncer tape behind":""),o.lw-16);
    o.st.style.fill=c===C.good?C.ink:c;o.dot.setAttribute("fill",c);o.box.style.stroke=c===C.bad?C.bad:"";
    var lines=mineR.slice(0,2).map(function(r){return["t"+r.step+" f"+r.frag+": "+(r.state==="merging"?"merging":r.state==="pull"?"PULL out":"PUSH "+r.pushed.length+"/"+D.M)+" · "+(r.ended?"open "+dur(r.age_s)+" when the "+(r.ended==="run ended"?"run ended":"trainers stopped"):dur(tn-r.since))+(r.attempt>1?" · attempt "+r.attempt:"")+(r.timeouts?" · "+r.timeouts+" timeout"+(r.timeouts>1?"s":""):"")+(r.members_left?" · relaunched":""),!r.ended&&(r.blocked||r.timeouts)?C.warn:C.ink2]});
    if(notape){lines.push(["syncer tape not visible on this host",C.warn]);lines.push([inf?"versions ≥ islands' applied BCAST":"no merge drawn",C.ink2])}
    else lines.push([last?"last merge t"+last.step+" f"+last.frag+" · "+dur(tn-last.ts)+" ago · q "+dur(last.quorum_s):"no merge yet",C.ink2]);
    if(!last&&D.foreign_tape)lines.push(["host tape: earlier run's syncer",C.warn]);
    if(last&&last.missed.length)lines.push(["missed "+(sft()?"island ":"trainer ")+last.missed.join(", ")+" (q "+last.quorum+")",C.ink2]);
    if(D.shards.length===1)lines.push(["5 min: ↑ "+D.traffic.push+" PUSH"+(fin(D.traffic.push_bytes)?" "+mb(D.traffic.push_bytes):"")+" · ↓ "+D.traffic.bcast+" applied",C.ink2]);
    if(D.behind&&!notape)lines.push(["syncer tape behind · no negative lag drawn",C.ink2]);
    lines=wrapLines(lines,o.lw,o.ln.length,5.5);
    o.ln.forEach(function(e,i){fitText(e,lines[i]?lines[i][0]:"",o.lw,5.5);e.style.fill=lines[i]?lines[i][1]:C.ink2});
    o.cells.forEach(function(cl,i){var f=sh.lo+i,r=mineR.filter(function(x){return x.frag===f})[0],stk=D.stuck.indexOf(f)>=0;
      cl.t.textContent="f"+f+" "+(notape&&inf?"≥"+inf[f]:D.versions[f]);cl.r.style.stroke=stk?C.bad:r?(r.state==="merging"?C.wt:C.delta):"";cl.r.style.strokeWidth=r||stk?1.6:1});
  });

  // Shared Store & Samplers (non-follow synced_group)
  if(L.store){
    var b=T.buffer||{};
    fitText(L.store.lat,fin(T.latest)?"LATEST v"+T.latest:"no release",L.store.w-10,5.8);
    fitText(L.store.info,fin(b.backlog)?"buffer "+Math.round(b.backlog):"buffer —",L.store.w-10,5.5);
    fitText(L.store.pub,D.publisher!=null?"trainer "+D.publisher+" weights":"",L.store.w-10,5.4);
    L.samp.forEach(function(x){x.card.s=fresh(x.card.s);paintSamplerMini(x.card)});
  }

  matrix(tn);
  renderElasticSwimlane(null,V);
}

function paintSamplerMini(o){
  var s=o.s;
  o.ver.textContent=fin(s.policy_version)?"v"+s.policy_version+(s.lag>0?" −"+s.lag:""):"v?";
  o.ver.style.fill=s.lag>=2?C.bad:s.lag===1?C.warn:C.ink;
  var c=s.live?(s.state==="sampling"?C.good:s.state==="waiting"?C.warn:C.wt):C.ink2;
  o.dot.setAttribute("fill",c);
  fitText(o.st,s.live?s.state:(s.status||"ended"),o.w-76);
  o.rate.textContent=(s.rate_gpm||0).toFixed(1)+" g/m";
}

// -- lag-heatcell fragment matrix + Direction 2 Sync Transport bar ---------------------
function toggleVersions(on){
  showVersions=typeof on==="boolean"?on:!showVersions;
  fmKey="";
  if(T&&D&&L)matrix(now());
  return showVersions}

function bindMatrixClick(host){
  if(!host||host._fmClickBound||typeof host.addEventListener!=="function")return;
  host._fmClickBound=true;
  host.addEventListener("click",function(e){
    var t=e&&e.target;
    var btn=t&&t.closest?t.closest("#fmVerBtn,[data-fm-ver]"):(t&&(t.id==="fmVerBtn"||(t.getAttribute&&t.getAttribute("data-fm-ver")))?t:null);
    if(!btn)return;
    toggleVersions()})}

function ageBarHtml(age,period,stuck,notape){
  if(notape)return '<span class="fm-agebar" style="display:block;height:3px;background:var(--line);border-radius:2px;margin-top:3px;overflow:hidden"><i style="display:block;height:3px;width:0%"></i></span>';
  if(!fin(age))return '<span class="fm-agebar" style="display:block;height:3px;background:var(--line);border-radius:2px;margin-top:3px;overflow:hidden"><i style="display:block;height:3px;width:0%"></i></span>';
  var cap=Math.max(60,(period||60)*3),pct=Math.max(8,Math.min(100,Math.round(100*age/cap)));
  var bg=stuck?"var(--bad)":age>(period||60)*1.5?"var(--warn)":"var(--ink2)";
  return '<span class="fm-agebar" style="display:block;height:3px;background:var(--line);border-radius:2px;margin-top:3px;overflow:hidden"><i style="display:block;height:3px;width:'+pct+'%;background:'+bg+'"></i></span>'}

function transportPanelHtml(tn){
  if(!hasTransportData())return "";
  var rows="",events=[];
  (D.trainers||[]).forEach(function(tr,k){
    var tp=islandTransport(tr);if(!tp)return;
    var fb=fin(tp.fabric_bytes)?tp.fabric_bytes:0,rb=fin(tp.r2_bytes)?tp.r2_bytes:0,tot=fb+rb;
    var r2=isR2Fallback(tr);
    var fPct=tot>0?Math.round(100*fb/tot):(r2?0:100),rPct=tot>0?(100-fPct):(r2?100:0);
    var lat=[];
    if(fin(tp.push_p50_s))lat.push("PUSH p50 "+dur(tp.push_p50_s)+(fin(tp.push_p95_s)?" / p95 "+dur(tp.push_p95_s):""));
    if(fin(tp.bcast_p50_s))lat.push("BCAST p50 "+dur(tp.bcast_p50_s)+(fin(tp.bcast_p95_s)?" / p95 "+dur(tp.bcast_p95_s):""));
    var badge=r2?'<span class="chip chip-r2" data-r2-fallback="1">R2 fallback</span>':'<span class="chip">yeto-fabric</span>';
    rows+='<div class="tp-tr-row" style="display:grid;grid-template-columns:160px minmax(120px,1fr) auto;gap:8px 12px;align-items:center;padding:5px 0;border-bottom:1px dashed var(--line);font-size:12px">'+
      '<div class="nn"><i class="sq" style="background:'+islandHue(k)+'"></i><b>Island '+esc(tr.id)+'</b> '+badge+'</div>'+
      '<div><div class="transport-bar" title="'+esc("yeto-fabric "+fPct+"% · R2 "+rPct+"%")+'"><div class="tb-fabric" style="width:'+fPct+'%"></div><div class="tb-r2" style="width:'+rPct+'%"></div></div>'+
      '<div class="ns">'+fPct+'% yeto-fabric'+(tot>0?' ('+esc(mb(fb))+')':'')+(rPct>0?' · '+rPct+'% R2'+(tot>0?' ('+esc(mb(rb))+')':''):'')+'</div></div>'+
      '<div class="ns mono">'+(lat.length?esc(lat.join(" · ")):"—")+'</div></div>';
    if(Array.isArray(tp.events))tp.events.forEach(function(e){events.push(Object.assign({island:tr.id},e))});
  });
  if(D.transport&&Array.isArray(D.transport.events))D.transport.events.forEach(function(e){events.push(e)});
  var tl="";
  if(events.length){
    tl='<div class="tp-tr-tl" style="margin-top:8px;font-size:11.5px;color:var(--ink2)"><b>Fallback events:</b> '+
      events.slice(-6).reverse().map(function(e){
        var ts=fin(e.ts)?dur(Math.max(0,tn-e.ts))+" ago":fin(e.at)?dur(Math.max(0,tn-e.at))+" ago":"";
        return '<span class="chip chip-r2" style="margin:2px 4px 2px 0">Island '+esc(e.island!=null?e.island:"?")+': '+esc((e.from||"fabric")+" → "+(e.to||"R2 fallback"))+(e.reason?" ("+esc(e.reason)+")":"")+(ts?" · "+esc(ts):"")+'</span>';
      }).join("")+'</div>'}
  return '<div class="tp-transport" data-d2-transport="1" style="margin-top:12px;padding-top:10px;border-top:1px solid var(--line)">'+
    '<div class="fmh"><b>Sync transport</b><span>yeto-fabric direct stream vs R2 fallback</span></div>'+rows+tl+'</div>'}

function matrix(tn){
  var P=D.P||0,H=D.H,hetero=hasHeteroShapes();
  var verBtn=!sft()?'<button type="button" class="btn fm-ver-btn'+(showVersions?' on':'')+'" id="fmVerBtn" data-fm-ver="1" aria-pressed="'+(showVersions?'true':'false')+'">Show versions</button>':'';
  var h='<div class="fmh"><div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap"><b>Fragment matrix</b><span>P '+P+' × M '+D.M+(H?(D.H_exact?' · H ':' · H ≤ ')+H:'')+(fin(D.period_s)?' · period ≈ '+dur(D.period_s):'')+(D.behind&&D.syncer_tape!==false?' · syncer tape behind':'')+'</span>'+
    (hetero?'<span class="chip chip-shape" data-hetero-shapes="1">hetero shapes</span>':'')+'</div>'+verBtn+'</div>';
  h+='<table class="fm" data-show-versions="'+(showVersions?'1':'0')+'"><tr><th class="rh">fragment</th>';
  for(var f=0;f<P;f++){
    var st=D.stuck.indexOf(f)>=0,lt=D.last_merge_ts[f],age=fin(lt)?Math.max(0,tn-lt):null;
    var tipTxt="fragment "+f+(D.shards.length>1?", shard "+shardOf(f):"")+(age!=null?", last merged "+dur(age)+" ago":D.syncer_tape===false?", merges not visible":", not merged yet")+(st?" (stuck)":"");
    h+='<th class="'+(st?"stuck":"")+'" title="'+esc(tipTxt)+'">f'+f+(D.shards.length>1?'·s'+shardOf(f):'')+ageBarHtml(age,D.period_s,st,D.syncer_tape===false)+'</th>'}
  h+='</tr><tr><th class="rh">Syncer<span class="ns">committed'+(D.syncer_tape===false?' (inferred)':' · round')+'</span></th>';
  for(f=0;f<P;f++){
    var r=D.rounds.filter(function(x){return x.frag===f})[0],cls="",s2="",lt2=D.last_merge_ts[f];
    if(r){cls=r.ended?"":r.blocked?"sy-stuck":r.state==="merging"?"sy-merge":"sy-gather";s2=(r.state==="merging"?"merging":r.state==="pull"?"PULL out":"PUSH "+r.pushed.length+"/"+D.M)+" t"+r.step+(r.ended?" · unmerged at the end":"")}
    var isFresh=T.live&&fin(lt2)&&tn-DELAY_S-lt2>=0&&tn-DELAY_S-lt2<4;
    if(D.syncer_tape===false&&D.inferred_versions){
      h+='<td title="'+esc("syncer tape not visible: at least v"+D.inferred_versions[f])+'"><div class="v">≥ v'+D.inferred_versions[f]+'</div><div class="s">inferred</div></td>';continue}
    h+='<td class="'+cls+(isFresh?" flash":"")+'" title="'+esc("committed v"+D.versions[f]+(r?"; step "+r.step+" open "+dur(r.age_s)+(r.ended?" when the "+(r.ended==="run ended"?"run ended":"trainers stopped"):"")+", pushed by "+(r.pushed.join(", ")||"none"):""))+'"><div class="v">v'+D.versions[f]+'</div>'+(s2?'<div class="s">'+s2+'</div>':'')+'</td>'}
  h+="</tr>";
  var finalOnSyncer=false;
  if(sft())h+=learnerRows(tn);else D.trainers.forEach(function(tr,k){
    var off=!tr.live&&!(tr.status==="done"||tr.finalized),shChip=islandShape(tr);
    var rowMeta=(tr.gpu||"")+(fin(tr.step)?" · step "+tr.step:fleet()?" · not trained yet":" · step —")+(tr.island_now?" · "+tr.island_now.state:off?" · "+(tr.status||"lost"):tr.failure?" · failed":"");
    h+='<tr><th class="rh"><span class="nn"><i class="sq" style="background:'+islandHue(k)+'"></i>Trainer '+esc(tr.id)+(shChip?' <span class="chip chip-shape fm-shape" data-shape="'+esc(shChip)+'">'+esc(shChip)+'</span>':'')+'</span><span class="ns">'+esc(rowMeta)+'</span></th>';
    for(var f=0;f<P;f++){
      var v=tr.versions?tr.versions[f]:null,lg=D.done?0:lag(tr,f),s=tr.since?tr.since[f]:null,pushed=(tr.pushed||{})[String(f)]!=null;
      var cls="hc "+(off||tr.failure?"off":lg>=2?"lag2":lg===1?"lag1":"lag0"),ready=fin(s)&&H&&s>=H;
      var mk=pushed?'<span class="mk dl" title="PUSH in flight">↑</span>':"";
      var ahead=fin(v)&&v>D.versions[f],fin_=D.done&&fin(v)&&fin(D.versions[f])&&v<D.versions[f];if(fin_)finalOnSyncer=true;
      var rsCost=fin(tr.reshard_ms)?", reshard "+tr.reshard_ms.toFixed(1)+"ms":fin(tr.translate_ms)?", translate "+tr.translate_ms.toFixed(1)+"ms":"";
      var tipTxt="anchor v"+(fin(v)?v:"n/a")+(fin_?": the island's last applied version; the final version v"+D.versions[f]+" is on the syncer (final cut)":"")+(lg?", "+lg+" merge(s) behind":", synced (lag 0)")+(ahead?", ahead of syncer tape":"")+(fin(s)?", "+s+" local step(s) since anchor":"")+(pushed?", pushed t"+tr.pushed[String(f)]+" in flight":"")+rsCost;
      var cellBody="";
      if(showVersions){
        cellBody='<div class="v">'+(fin(v)?"v"+v:"—")+(lg?' <span class="'+(lg>=2?"bd":"wn")+'">−'+lg+'</span>':'')+'</div>'+
          (fin_?'<div class="s">final v'+D.versions[f]+'</div>':'')+
          (fin(s)?'<div class="s">'+s+(H?"/"+H:"")+'</div><div class="b"><i class="'+(ready?"rdy":"")+'" style="width:'+Math.min(100,H?100*s/H:0)+'%"></i></div>':'');
      }else{
        if(!fin(v))cellBody='<div class="v">—</div>';
        else if(fin_)cellBody='<div class="v">·</div><div class="s">final v'+D.versions[f]+'</div>';
        else if(lg>=2)cellBody='<div class="v bd">'+lg+'</div>';
        else if(lg===1)cellBody='<div class="v wn">1</div>';
        else cellBody='<div class="v">·</div>';
      }
      h+='<td class="'+cls+'" data-lag="'+lg+'" data-ver="'+(fin(v)?"v"+v:"")+'" title="'+esc(tipTxt)+'">'+mk+cellBody+'</td>'}
    h+="</tr>"});
  h+='</table><div class="fmlg">'+(sft()?
    '<span><b>tN</b> last contribution (base v in cell)</span><span class="dl"><b>↑</b> PUSH accepted</span><span>tint: lag behind syncer</span>':
    '<span><b>·</b> lag 0 (synced)</span><span><b class="wn">1</b> 1 merge behind</span><span><b class="bd">2+</b> ≥2 behind</span><span class="dl"><b>↑</b> PUSH in flight</span>'+(finalOnSyncer?'<span><b>final</b> committed on syncer (the final version is on the syncer)</span>':''))+
    '</div>'+transportPanelHtml(tn);
  if(h!==fmKey){L.fm.innerHTML=h;fmKey=h}
  var fm=L.fm,more=fm.scrollWidth>fm.clientWidth+1,hs=more&&fm.querySelector?fm.querySelector(".fmh span"):null;
  if(hs&&!hs.querySelector(".fmmore")){var m=document.createElement("b");m.className="fmmore";m.textContent=" · scroll ⟶";hs.appendChild(m)}}

function learnerRows(tn){var P=D.P||0,h="";
  D.trainers.forEach(function(tr,k){var shChip=islandShape(tr);
    h+='<tr><th class="rh"><span class="nn"><i class="sq" style="background:'+islandHue(k)+'"></i>Island '+esc(tr.id)+(shChip?' <span class="chip chip-shape fm-shape">'+esc(shChip)+'</span>':'')+'</span><span class="ns">'+esc([tr.name,"step "+(fin(tr.step)?tr.step:"n/a"),tr.live?null:tr.status].filter(Boolean).join(" · "))+'</span></th>';
    for(var f=0;f<P;f++){var c=(tr.contrib||[])[f],lg=lag(tr,f),pu=(tr.pushed||{})[String(f)];
      var mk=pu!=null?'<span class="mk dl">↑</span>':"";
      var cls="hc "+(!tr.live?"off":lg>=2?"lag2":lg===1?"lag1":"lag0");
      h+='<td class="'+cls+'" title="'+esc((c?"last contribution: merge t"+c.step+", base v"+c.base+(fin(c.staleness)?", staleness "+c.staleness:"")+", arrived "+dur(tn-c.ts)+" ago":"no contribution on syncer tape")+(lg?"; "+lg+" merge(s) pending":"")+(pu!=null?"; PUSH accepted for t"+pu:""))+'">'+mk+'<div class="v">'+(c?"t"+c.step:"—")+'</div><div class="s">'+(c?"base v"+c.base+(c.staleness?" · s"+c.staleness:""):"—")+'</div></td>'}
    h+="</tr>"});
  return h}

// -- Direction 2: SSH elastic pool membership swimlane hook (no-op when absent) --------
function renderElasticSwimlane(hostEl,view){
  var prevV=V,prevD=D;
  if(view){V=view;D=view.topology&&view.topology.diloco||D}
  var data=allElasticData();
  var hasData=data.rows.length>0||data.events.length>0;
  var target=hostEl||$("elasticSwimlane");
  if(!hasData){
    if(target){target.innerHTML="";target.hidden=true}
    V=prevV;D=prevD;return false}
  if(!target&&typeof document!=="undefined"&&document.createElement){
    var anchor=$("aSamplers")||$("syncHero")||(L&&L.fm);
    if(anchor){
      target=document.createElement("div");target.id="elasticSwimlane";target.className="tp-elastic-wrap";
      if(anchor.parentNode&&anchor.parentNode.appendChild)anchor.parentNode.appendChild(target);
      else if(anchor.appendChild)anchor.appendChild(target)}}
  if(!target){V=prevV;D=prevD;return false}
  target.hidden=false;
  // Normalize node rows from explicit membership segments or derive from role-switch events
  var rows=data.rows.slice();
  if(!rows.length&&data.events.length){
    var byNode={};
    data.events.forEach(function(e){(byNode[e.node]=byNode[e.node]||[]).push(e)});
    Object.keys(byNode).sort().forEach(function(n){
      var evs=byNode[n].slice().sort(function(a,b){return (a.ts||0)-(b.ts||0)});
      var segs=[],tMin=(evs[0].ts||0)-300,tMax=(evs[evs.length-1].ts||0)+300;
      var curT=tMin,curRole=evs[0].from||"sampler";
      evs.forEach(function(e){var t=fin(e.ts)?e.ts:curT+150;segs.push({role:curRole,t0:curT,t1:t});curRole=e.to||"trainer";curT=t});
      segs.push({role:curRole,t0:curT,t1:Math.max(tMax,curT+150)});
      rows.push({node:n,segments:segs})})}
  var t0=Infinity,t1=-Infinity;
  rows.forEach(function(r){(r.segments||[]).forEach(function(s){if(fin(s.t0)&&s.t0<t0)t0=s.t0;if(fin(s.t1)&&s.t1>t1)t1=s.t1})});
  if(!fin(t0)||!fin(t1)||t1<=t0){t0=0;t1=1}
  var W=640,lblW=120,rowH=22,H=Math.max(44,rows.length*rowH+20);
  var roleCol=function(r){var k=String(r||"").toLowerCase();return k.indexOf("train")>=0?"var(--delta,#a78bfa)":k.indexOf("drain")>=0?"var(--warn,#eab308)":"var(--traj,#e08245)"};
  var svgBody=rows.map(function(r,idx){
    var y=10+idx*rowH;
    var segs=(r.segments||[]).map(function(s){
      var x0=lblW+((s.t0-t0)/(t1-t0))*(W-lblW-12),x1=lblW+((s.t1-t0)/(t1-t0))*(W-lblW-12);
      return '<rect x="'+x0.toFixed(1)+'" y="'+(y+3)+'" width="'+Math.max(3,x1-x0).toFixed(1)+'" height="14" rx="3" fill="'+roleCol(s.role)+'" fill-opacity="0.82"><title>'+esc(r.node+': '+s.role)+'</title></rect>';
    }).join("");
    return '<text x="4" y="'+(y+14)+'" style="font:11px var(--mono);fill:var(--ink2)">'+esc(clip(r.node,16))+'</text>'+segs;
  }).join("");
  target.innerHTML='<div class="tp-elastic" data-d2-elastic="1" style="margin-top:10px;padding-top:8px;border-top:1px solid var(--line)">'+
    '<div class="fmh"><b>Pool membership (SSH elastic roles)</b><span>'+data.events.length+' switch(es)</span></div>'+
    '<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Elastic pool role membership swimlane">'+svgBody+'</svg>'+
    '<div class="fmlg"><span style="color:var(--traj)">■ sampler</span><span style="color:var(--delta)">■ trainer</span><span style="color:var(--warn)">■ draining</span></div></div>';
  V=prevV;D=prevD;return true}

// -- particles -------------------------------------------------------------------------
function pathOf(f){var k=-1;D.trainers.forEach(function(t,i){if(t.id===f.i)k=i});if(k<0)return null;
  if(f.k==="p")return L.pair[k].row[f.sh]&&L.pair[k].row[f.sh].push;
  if(f.k==="b")return L.pair[k].row[f.sh]&&L.pair[k].row[f.sh].bcast;
  return null}
function bufferPath(f){var k=-1;
  if(f.k==="g"&&L.store){(T.samplers||[]).forEach(function(s,i){if(s.id===f.s)k=i});return k>=0&&L.samp[k]?L.samp[k].lane:null}
  D.trainers.forEach(function(t,i){if(t.id===f.i)k=i});if(k<0)return null;
  var tk=L.store?L.trunk[k]:null;return tk?(f.k==="r"?tk.read:f.k==="u"?tk.up:null):null}
function bufferParticles(ctx,td){(T.flows||[]).forEach(function(f){var t0=f.k==="u"&&fin(f.u0)?f.u0:f.t,d=f.k==="u"&&fin(f.u0)?Math.max(1.2,f.t-f.u0):1.8,u=(td-t0)/d;
  if(u<0||u>1||"gru".indexOf(f.k)<0)return;var p=bufferPath(f);if(!p)return;var pt=U.at(p,f.k==="u"?(u*d%1.2)/1.2:u*u*(3-2*u)),c=f.k==="u"?C.wt:C.traj;
  ctx.fillStyle=c;ctx.beginPath();ctx.arc(pt[0],pt[1],f.k==="u"?2.6:2,0,6.2832);ctx.fill()})}
function particles(ctx,td){
  ctx.setTransform(L.dpr*L.scale,0,0,L.dpr*L.scale,0,0);ctx.font="600 9.5px ui-monospace,monospace";
  if(D.kind==="synced_group")bufferParticles(ctx,td);
  for(var i=0;i<D.flows.length;i++){var f=D.flows[i];if(f.t0>td)break;var d=Math.max(f.t1-f.t0,1.3),u=(td-f.t0)/d;if(u>1)continue;
    var p=pathOf(f);if(!p)continue;var c={p:C.delta,b:C.wt}[f.k]||C.wt,r=fin(f.b)?1.6+Math.max(0,Math.log10(f.b/1e6))*0.9:2.1;
    var e=u*u*(3-2*u),pt=U.at(p,e),bk=U.at(p,Math.max(0,e-0.05));
    ctx.strokeStyle=c;ctx.fillStyle=c;ctx.lineWidth=r*1.3;ctx.lineCap="round";ctx.globalAlpha=f.a?0.25:0.45;ctx.beginPath();ctx.moveTo(bk[0],bk[1]);ctx.lineTo(pt[0],pt[1]);ctx.stroke();
    ctx.globalAlpha=f.a?0.6:1;ctx.beginPath();ctx.arc(pt[0],pt[1],r,0,6.2832);ctx.fill();ctx.globalAlpha=1;
    if(f.k==="p"||f.k==="b")ctx.fillText("f"+f.f,pt[0]+5,pt[1]-5)}}
function frame(ts){raf=null;if(!L||!T)return;
  var dt=lastTick==null?0:Math.max(0,Math.min(0.1,(ts-lastTick)/1000));lastTick=ts;acc+=dt;if(acc>=0.25){acc=0;paint()}
  var ctx=L.ctx;if(!ctx)return;ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,L.cv.width,L.cv.height);
  if(T.live&&!U.reduced())particles(ctx,now()-DELAY_S);
  if(!document.hidden)raf=requestAnimationFrame(frame)}
function kick(){if(raf==null&&!document.hidden&&typeof requestAnimationFrame==="function"&&T&&T.live){lastTick=null;raf=requestAnimationFrame(frame)}}

// -- tooltips (all moved details: PUSH/BCAST aggregate, snapshot hash, frag vector, GPU/HBM, transport, shape) --
function row(k,v){return '<div class="row"><span>'+esc(k)+'</span><span>'+esc(v==null?"n/a":v)+"</span></div>"}
function tipHtml(key){
  var a=key.split(":"),tn=now(),tr=null;
  D.trainers.forEach(function(t,i){if(t.id===a[1]||(a[0]==="pair"&&String(i)===a[1]))tr=t});
  if(a[0]==="trn"&&tr&&sft()){
    var ln=tr.learner||{},lp=tr.last_push,la=tr.last_apply,sh0=islandShape(tr);
    return '<div class="h">Learner '+esc(tr.id+(tr.name?" · "+tr.name:""))+'</div>'+row("island status",tr.status)+row("step",(fin(tr.step)?tr.step:"n/a")+" / "+(tr.steps_total||"n/a"))+
      row("loss",fin(ln.loss)?ln.loss.toFixed(4):null)+row("learning rate",lr(tr.lr))+row("tokens / s",kn(ln.tps))+row("step time",fin(ln.step_s)?dur(ln.step_s):null)+
      row("parallel layout",sh0||ln.layout)+row("data",ln.dataset)+
      row("last PUSH",lp?"f"+lp.frag+" into t"+lp.step+" · base v"+lp.base+" · "+kn(lp.tokens)+" tok":null)+
      row("last apply",la?"step "+la.step+(fin(la.apply_s)?" · "+la.apply_s.toFixed(1)+"s":""):null)+row("merges since apply",tr.pending_n)}
  if(a[0]==="trn"&&tr){
    var sh1=islandShape(tr),tp1=islandTransport(tr),rs1=activeRoleSwitch(tr,tn);
    var gu=fin(tr.gpu_util)?Math.round(tr.gpu_util)+"%"+(fin(tr.mem_pct)?" · HBM "+Math.round(tr.mem_pct)+"%":""):null;
    var lp1=tr.last_push,lb1=tr.last_bcast;
    var out='<div class="h">Island '+esc(tr.id+(tr.name?" · "+tr.name:""))+'</div>'+
      row("status",tr.status)+row("local step",fin(tr.step)?tr.step:(fleet()?"not trained yet":"—"))+
      row("outer sweep",fin(tr.outer)?tr.outer+" complete sweep"+(tr.outer===1?"":"s"):null)+
      (sh1?row("parallel shape",sh1):"")+
      (tp1?row("transport",isR2Fallback(tr)?"R2 fallback"+(tp1.fallback_reason?" ("+tp1.fallback_reason+")":""):"yeto-fabric"):"")+
      (rs1?row("elastic switch",rs1.from+" → "+rs1.to+(rs1.age!=null?" · "+dur(rs1.age)+" ago":"")):"")+
      row("policy hash",tr.hash||"no snapshot yet")+
      row("fragment versions",tr.versions?"["+tr.versions.join(", ")+"]":"not on tape")+
      row("BCAST pending",tr.pending_n)+(gu?row("GPU / HBM",gu):"")+row("applied lr",lr(tr.lr))+
      row("last PUSH",lp1?"f"+lp1.frag+" t"+lp1.step+" base v"+lp1.base+" · "+mb(lp1.bytes)+(lp1.wire?" wire":"")+(fin(lp1.p2p_s)?" · PULL→PUSH "+dur(lp1.p2p_s):""):tr.full_push?(tr.full_push.count||0)+" last rnd · "+(tr.full_push.total||0)+" in run"+(tr.full_push.overwritten?" · "+tr.full_push.overwritten+" overwritten":""):null)+
      row("last BCAST",lb1?"f"+lb1.frag+" v"+lb1.v+" · "+mb(lb1.bytes)+(lb1.overwrite?" · overwrite":lb1.catch_up?" · catch-up":"")+(fin(lb1.queue_s)?" · queue "+dur(lb1.queue_s):""):tr.full_push?"applied in round (aggregate)":null)+
      (tr.island?row("in-island rollout","round "+(fin(tr.island.round)?tr.island.round:"—")+(tr.island.served?" · serving yeto:"+tr.island.served.v+":"+tr.island.served.hash:"")+(fin(tr.island.groups)?" · "+tr.island.groups+" grp/rnd":"")):"")+
      (fleet()&&mine(tr).length?row("pools",mine(tr).map(function(p){var srcL=p.pool&&p.source?(p.source==="miles"?"Miles native":"external pool"):null;return [p.id,p.pool&&p.pool.provider,srcL].filter(Boolean).join(" · ")}).join("; ")):"")+
      row("last event",fin(tr.last_event_ts)?dur(tn-tr.last_event_ts)+" ago":null)+spareRows(tr);
    return out}
  if(a[0]==="smpmore"&&tr){
    var off=Math.max(0,parseInt(a[2],10)||0),rem=mine(tr).slice(off).map(fresh);
    return rem.map(function(pc){var pp=pc.pool||{};
      return '<div class="h">'+(pp.source==="miles"?"Miles native sampler ":pp.source==="external"?"External pool ":"Pool ")+esc(pc.id)+'</div>'+
        (pp.provider?row("provider",pp.provider):"")+row("engine",pc.engine)+row("precision",pc.precision)+
        row("cards",(pc.card||"GPU")+(fin(pc.gpus)?" × "+pc.gpus:""))+
        row("serving",fin(pc.policy_version)?"v"+pc.policy_version:"no release loaded")+row("status",pc.live?pc.state:pc.status)}).join("")}
  if(a[0]==="smp"){
    var sid=a.slice(1).join(":"),p=fpool(sid),pc=p?poolCard(p):null;
    if(pc){var pp=pc.pool||{};return '<div class="h">'+(pp.source==="miles"?"Miles native sampler ":pp.source==="external"?"External pool ":"Pool ")+esc(pc.id)+'</div>'+
      row("provider",pp.provider)+row("engine",pc.engine)+row("precision",pc.precision)+row("cards",(pc.card||"GPU")+(fin(pc.gpus)?" × "+pc.gpus:""))+
      row("samplers (up / all)",pc.nlive+" / "+pc.n)+row("serving",fin(pc.policy_version)?"v"+pc.policy_version:"no release loaded")+
      row("status",pc.live?pc.state:pc.status)+row("rate",(pc.rate_gpm||0).toFixed(1)+" g/min")}
    var ss=(T.samplers||[]).filter(function(x){return x.id===sid})[0];
    if(ss)return '<div class="h">Sampler '+esc(ss.id)+'</div>'+row("engine",ss.engine)+row("card",ss.card)+row("state",ss.live?ss.state:ss.status)+row("version",fin(ss.policy_version)?"v"+ss.policy_version:"v?")+row("rate",(ss.rate_gpm||0).toFixed(1)+" g/min")}
  if(a[0]==="store"){var b=T.buffer||{};return '<div class="h">Run Store</div>'+row("latest",fin(T.latest)?"v"+T.latest:"no release")+row("backlog",fin(b.backlog)?Math.round(b.backlog)+" groups":"n/a")+
    (D.publisher!=null?row("publisher","samplers load trainer "+D.publisher+"'s weights"):"")}
  if(a[0]==="syn"){var sh=D.shards[+a[1]],l=sh.last||{};return '<div class="h">'+(D.shards.length>1?"Syncer shard "+sh.index:"Syncer")+'</div>'+
    row("committed global step",fin(sh.step)?sh.step+" ("+(D.P||"P")+" steps/sweep)":null)+row("fragments",sh.lo+"–"+(sh.hi-1))+row("merges",sh.merges)+
    row("last merge",l.step!=null?"t"+l.step+" f"+l.frag+" base v"+l.base:null)+
    row("responded / expected",(l.responded||[]).join(",")+" / "+(l.expected||[]).join(","))+
    row("quorum wait",fin(l.quorum_s)?dur(l.quorum_s):null)+row("merge / checkpoint",(fin(l.merge_s)?l.merge_s.toFixed(2)+"s":"n/a")+" / "+(fin(l.checkpoint_s)?l.checkpoint_s.toFixed(2)+"s":"n/a"))+
    row("quorum wait p50",fin(D.quorum_p50_s)?dur(D.quorum_p50_s):null)+(D.config?row("config",cfgBits(D.config).join(" · ")):"")}
  if(a[0]==="pair"&&tr){
    var lp2=tr.last_push,lb2=tr.last_bcast,tp2=islandTransport(tr);
    var ps=D.flows.filter(function(f){return f.i===tr.id&&f.k==="p"}).slice(-4).reverse(),bs=D.flows.filter(function(f){return f.i===tr.id&&f.k==="b"}).slice(-4).reverse();
    return '<div class="h">'+(sft()?"Island ":"Island ")+esc(tr.id)+' ↔ Syncer'+(D.shards.length>1?" shard "+a[2]:"")+'</div>'+
      (tp2?row("transport",isR2Fallback(tr)?"R2 fallback"+(tp2.fallback_reason?" ("+tp2.fallback_reason+")":""):"yeto-fabric"):"")+
      row("last PUSH",lp2?"f"+lp2.frag+" t"+lp2.step+" base v"+lp2.base+" · "+mb(lp2.bytes)+(lp2.wire?" wire":"")+(fin(lp2.p2p_s)?" · PULL→PUSH "+dur(lp2.p2p_s):""):tr.full_push?"full-parameter PUSH (aggregate)":"none")+
      row("last BCAST",lb2?"f"+lb2.frag+" v"+lb2.v+" · "+mb(lb2.bytes)+(lb2.overwrite?" · overwrite":lb2.catch_up?" · catch-up":"")+(fin(lb2.queue_s)?" · queue "+dur(lb2.queue_s):""):tr.full_push?"applied in round (aggregate)":"none")+
      (ps.length?'<div class="h">recent PUSHes</div>'+ps.map(function(f){return row("f"+f.f,mb(f.b)+" · "+dur(f.t1-f.t0)+" · "+dur(tn-f.t1)+" ago")}).join(""):"")+
      (bs.length?'<div class="h">recent BCASTs</div>'+bs.map(function(f){return row("f"+f.f,dur(f.t1-f.t0)+" · "+dur(tn-f.t0)+" ago")}).join(""):"")}
  return ""}

function tip(e){var tp=$("topoTip");if(!tp||!L||!T)return;var g=e.target&&e.target.closest&&e.target.closest("[data-td]");
  if(!g){tp.style.display="none";return}var h=tipHtml(g.getAttribute("data-td"));if(!h){tp.style.display="none";return}
  tp.innerHTML=h;tp.style.position="fixed";tp.style.zIndex="60";tp.style.display="block";
  var vwW=(typeof window!=="undefined"&&fin(window.innerWidth)&&window.innerWidth>0)?window.innerWidth:1440;
  var vhH=(typeof window!=="undefined"&&fin(window.innerHeight)&&window.innerHeight>0)?window.innerHeight:900;
  var tw=tp.offsetWidth||240,th=tp.offsetHeight||160,pad=8,gap=14;
  var cx=fin(e.clientX)?e.clientX:0,cy=fin(e.clientY)?e.clientY:0;
  var x=cx+gap,y=cy+gap;
  if(x+tw>vwW-pad)x=cx-tw-gap;
  if(y+th>vhH-pad)y=cy-th-gap;
  x=Math.max(pad,Math.min(x,Math.max(pad,vwW-tw-pad)));
  y=Math.max(pad,Math.min(y,Math.max(pad,vhH-th-pad)));
  tp.style.left=Math.round(x)+"px";tp.style.top=Math.round(y)+"px"}

// -- compact <=4-item toggleable legend (no T/R/arch swatches) -------------------------
function bindLegendClick(){
  var lg=$("topoLg");if(!lg||lg._lgClickBound||typeof lg.addEventListener!=="function")return;
  lg._lgClickBound=true;
  lg.addEventListener("click",function(e){
    var t=e&&e.target;
    var btn=t&&t.closest?t.closest("#topoLgBtn,[data-lg-toggle]"):(t&&(t.id==="topoLgBtn"||(t.getAttribute&&t.getAttribute("data-lg-toggle")))?t:null);
    if(!btn)return;
    legendOpen=!legendOpen;legend(true)})}

function legend(on){
  var lg=$("topoLg");if(!lg)return;if(v1Legend==null)v1Legend=lg.innerHTML;
  if(!on){if(lg.innerHTML!==v1Legend)lg.innerHTML=v1Legend;return}
  bindLegendClick();
  var items=sft()?
    '<span class="tp-lg-item" style="color:var(--delta)"><i class="ln"></i>Fragment delta PUSH (learner → syncer)</span>'+
    '<span class="tp-lg-item" style="color:var(--wt)"><i class="ln"></i>BCAST weights</span>'+
    '<span class="tp-lg-item"><i class="cd" style="background:var(--good)"></i><i class="cd" style="background:var(--warn)"></i><i class="cd" style="background:var(--ink2)"></i>Status</span>':
    '<span class="tp-lg-item" style="color:var(--delta)"><i class="ln"></i>Fragment delta PUSH</span>'+
    '<span class="tp-lg-item" style="color:var(--wt)"><i class="ln"></i>BCAST weights</span>'+
    '<span class="tp-lg-item" style="color:var(--warn)"><i class="lnd"></i>Blocked / R2 fallback</span>'+
    '<span class="tp-lg-item"><i class="cd" style="background:var(--good)"></i><i class="cd" style="background:var(--warn)"></i><i class="cd" style="background:var(--bad)"></i>Status</span>';
  lg.innerHTML='<button type="button" class="btn tp-lg-btn" id="topoLgBtn" data-lg-toggle="1" aria-expanded="'+(legendOpen?'true':'false')+'" style="font-size:11px;padding:2px 8px">Legend</button>'+
    '<span class="tp-lg-items" id="topoLgItems"'+(legendOpen?'':' hidden')+'>'+items+'</span>'}

// -- entry ---------------------------------------------------------------------------------
function render(view,offline){
  var box=$("topoBox"),host=$("topo");if(!box||!host)return false;
  var t=view&&view.topology,lay=(view&&view.layout)||{};
  if(!t||!t.diloco){
    if(T){T=null;D=null;L=null;legend(false)}
    var tp0=$("topoTip");if(tp0){tp0.style.display="none";tp0.style.position="";tp0.style.zIndex=""}
    var sh0=$("syncHero");if(sh0)sh0.innerHTML="";
    if(lay.kind)box.setAttribute("title","layout: "+(lay.kind==="async"?"async-grpo":lay.kind)+" ("+lay.reason+")");
    return false}
  box.removeAttribute("title");
  U=YetoTopo.util;box.hidden=false;
  t.live=!offline&&((view.overview||{}).mode==="live");T=t;D=t.diloco;V=view;recvAt=U.clock();C=colors();
  if(!(D.shards||[]).length)D.shards=[{index:0,lo:0,hi:0,step:0,merges:0,state:"idle",attempt_max:1,last:null}];
  legend(true);
  var W=host.clientWidth||1200;
  if(!L||L.shape!==shape()||vw(L.W)!==vw(W)||(host.contains&&!host.contains(L.svg)))build(host);
  var live=D.trainers.filter(function(x){return x.live}).length,rolls=D.trainers.filter(function(x){return x.island}).length;
  if(D.roster_spare)live=D.roster;
  var liveSamp=(t.samplers||[]).filter(function(s){return s.live}).length;
  // Short summary in #topoNote; full 240-char layout diagnostic demoted to ⓘ tooltip/popover
  var shortNote=live+"/"+D.M+(sft()?" learner(s)":" trainer(s)")+" live"+(D.roster_spare?" ("+D.roster_spare+" replacing a lost node)":"")+
    (D.fleet?" · "+liveSamp+" sampler(s) in "+D.fleet.islands.length+" island(s)":"")+(D.shards.length>1?" · "+D.shards.length+" shards":"");
  var diag="layout: "+D.kind.replace("_"," ")+" ("+D.layout_reason+") · "+(sft()?D.trainers.length+" learner island(s), no rollout":D.kind==="island"?rolls+" island(s): trainer + in-island rollout":liveSamp+" live sampler(s)"+(D.fleet?" in "+D.fleet.islands.length+" island(s)":""))+" · "+live+"/"+D.M+(sft()?" learner(s)":" trainer(s)")+" live"+(D.roster_spare?" ("+D.roster_spare+" replacing a lost node)":"")+" · syncer "+(D.shards.length>1?D.shards.length+" shards":"1 process")+
    (t.live?" · replayed "+DELAY_S+" s behind the newest tape data":" · offline snapshot");
  var noteEl=$("topoNote");
  if(noteEl){
    noteEl.textContent=shortNote;
    noteEl.setAttribute("data-diag",diag);
    var heteroChip=hasHeteroShapes()?' <span class="chip chip-shape" data-hetero-shapes="1">hetero shapes</span>':"";
    var infoBtn=typeof YetoUI!=="undefined"&&YetoUI&&typeof YetoUI.infoBtn==="function"?YetoUI.infoBtn(diag,"Topology layout details"):
      '<button type="button" id="topoInfo" class="info-btn" data-info="'+esc(diag)+'" title="'+esc(diag)+'" aria-label="Topology layout details">&#9432;</button>';
    noteEl.innerHTML=esc(shortNote)+heteroChip+" "+infoBtn}
  paint();kick();
  if(!redrawBound&&typeof YetoShell!=="undefined"&&YetoShell&&typeof YetoShell.registerRedraw==="function"){
    redrawBound=true;
    YetoShell.registerRedraw(function(){
      if(!T||!D)return;
      var h=$("topo");if(!h)return;
      var w=h.clientWidth||0;
      if(w>0){if(!L||L.shape!==shape()||vw(w)!==vw(L.W)||(h.contains&&!h.contains(L.svg)))build(h);else fit()}
      if(L)paint()})}
  if(!bound){bound=true;
    host.addEventListener("mousemove",tip);
    host.addEventListener("mouseleave",function(){var tp=$("topoTip");if(tp)tp.style.display="none"});
    if(typeof window!=="undefined"&&window.addEventListener)window.addEventListener("scroll",function(){var tp=$("topoTip");if(tp)tp.style.display="none"},{passive:true});
    host.addEventListener("click",function(e){
      if(!T||!D)return;
      var tg=e&&e.target;
      var node=tg&&tg.closest?tg.closest("[data-island-id]"):(tg&&tg.getAttribute&&tg.getAttribute("data-island-id")?tg:null);
      if(!node)return;
      var iid=node.getAttribute("data-island-id");
      if(iid!=null&&typeof YetoShell!=="undefined"&&YetoShell&&typeof YetoShell.goView==="function")YetoShell.goView("islands",{island:iid})});
    if(document.addEventListener)document.addEventListener("visibilitychange",kick);
    if(typeof MutationObserver!=="undefined"){var mo=new MutationObserver(function(){C=colors();if(T&&L)paint()});mo.observe(document.documentElement,{attributes:true,attributeFilter:["data-theme"]})}
    var rt=null;if(typeof window!=="undefined"&&window.addEventListener)window.addEventListener("resize",function(){clearTimeout(rt);rt=setTimeout(function(){if(!T||!L)return;var w=host.clientWidth;if(w>0){if(vw(w)!==vw(L.W))build(host);else fit();paint()}},150)})}
  return true}

// -- the page's top cards and "Islands now" table for a DiLoCo run (sft.js) ----------------------
function ago(t,tn){return fin(t)?dur(tn-t)+" ago":"n/a"}
function kpis(view,kp){
  var t=view&&view.topology,d=t&&t.diloco;if(!d)return kp;U=YetoTopo.util;
  var tn=(view.overview||{}).now||t.now,trs=d.trainers,isl=d.kind==="island",live=d.roster_spare?d.roster:trs.filter(function(x){return x.live}).length,rolls=trs.filter(function(x){return x.island});
  var eng=rolls.reduce(function(a,x){return a+(x.island.engines||0)},0),pls={};rolls.forEach(function(x){if(x.island.placement)pls[x.island.placement]=1});
  var pl=Object.keys(pls),co=rolls.some(function(x){return x.island.colocated});
  var pct=function(x){return fin(x)?Math.round(100*x)+"%":"—"},sh=d.shards[0]||{},open=d.rounds.filter(function(r){return !r.ended}).length,pend=trs.filter(function(x){return x.live}).reduce(function(a,x){return a+x.pending_n},0);
  var oldest=trs.filter(function(x){return x.live&&fin(x.pending_oldest_ts)}).map(function(x){return x.pending_oldest_ts});
  var out=[];
  kp.forEach(function(c){var k=c[0];
    if(k==="Islands active / total"){if(isl)c=[k,c[1],"trainers "+live+"/"+trs.length+" · in-island rollout engines "+(eng||rolls.length)+" ("+(pl.join(", ")||"placement n/a")+(co?", shared GPU":"")+")"];out.push(c)}
    else if(k==="Groups trained / written"){if(isl){var gt=trs.reduce(function(a,x){return a+(x.trained_groups||0)},0),nr=rolls.some(function(x){return x.island.groups_src==="trained"}),gr=rolls.reduce(function(a,x){return a+(x.island.groups_total||0)},0);
      out.push(["Groups trained / rolled out",gt+" / "+(nr?"—":gr),nr?"in-island rollout does not report its groups (full parameter): every trained group came from it · "+trs.map(function(x){return "island "+x.id+" trained "+(x.trained_groups||0)}).join(" · "):
        trs.map(function(x){return "island "+x.id+" "+(x.trained_groups||0)+"/"+(x.island?x.island.groups_total:0)}).join(" · ")+" · in-island rollout, whole run"])}else out.push(c)}
    else if(k==="Policy version / releases"){var steps=trs.map(function(x){return fin(x.step)?x.step:"—"}).join(" · "),outs={};trs.forEach(function(x){if(fin(x.outer))outs[x.outer]=1});
      out.push(["Syncer global step / local steps",d.shards.map(function(s){return s.step}).join("+")+" / "+steps,"outer sweep "+(Object.keys(outs).length?Object.keys(outs).join(", "):"—")+" · "+trs.map(function(x){return "trainer "+x.id+(fin(x.step)?" local "+x.step:d.kind==="synced_group"&&d.follow&&d.fleet?" not trained yet":" local —")}).join(" · ")+" (local steps are per island, not comparable)"])}
    else if(k.indexOf("Rejected")===0){if(isl){var zv=rolls.map(function(x){return x.island.zero_var_recent}).filter(fin),tr=trs.map(function(x){return x.truncated}).filter(fin);
      out.push(["In-island rollout: zero-var / truncated",pct(zv.length?zv.reduce(function(a,b){return a+b},0)/zv.length:null)+" / "+(tr.length?pct(Math.max.apply(null,tr)):"—"),
        rolls.map(function(x){return "island "+x.id+" zero-var "+pct(x.island.zero_var_recent)}).join(" · ")+" (median of the last rounds)"+(tr.length?"":" · truncation not reported by the trainers")])}else out.push(c)}
    else if(k==="Buffer backlog"){var bb=["Fragment rounds in flight / BCAST pending",open+" / "+pend,(oldest.length?"oldest merged-not-applied "+dur(tn-Math.min.apply(null,oldest)):"every merged fragment applied")+(open?" · "+d.rounds.filter(function(r){return !r.ended}).slice(0,3).map(function(r){return "t"+r.step+" f"+r.frag}).join(", "):d.rounds.length?" · "+d.rounds.length+" unmerged at the end":"")+(d.config?"":" · PULL-only rounds not on the tapes")];
      if(isl)out.push(bb);else{out.push(c);out.push(bb)}}
    else if(k==="Syncer outer step")out.push(["Syncer",d.done?"done":"roster "+d.roster+"/"+d.M,(d.done?"every trainer finished · roster "+d.M+" · ":"")+"last merge "+ago(d.last_merge_ts_any,tn)+" · quorum wait p50 "+(fin(d.quorum_p50_s)?dur(d.quorum_p50_s):"—")+" · "+(sh.merges||0)+" merges · P "+(d.P||"—")+(d.behind?" · syncer tape behind the islands":"")]);
    else if(k==="Syncer RSS"){}
    else out.push(c)});
  return out}
function table(view){var d=view&&view.topology&&view.topology.diloco;if(!d)return null;U=YetoTopo.util;var by={};d.trainers.forEach(function(t){by[t.id]=t});
  return{trainers:by,P:d.P,
    step:function(c){var t=by[c.id];return t?(fin(t.step)?t.step:"—")+" / "+(fin(t.outer)?"sweep "+t.outer:"sweep —"):null},
    push:function(c,tn){var t=by[c.id];if(!t)return null;var p=t.last_push,b=t.last_bcast;
      return (p?"↑ f"+p.frag+" t"+p.step+" · "+dur(tn-p.ts)+" ago":t.full_push?"↑ "+(t.full_push.count||0)+" PUSH last round, "+(t.full_push.total||0)+" in the run"+(t.full_push.overwritten?" · overwritten "+t.full_push.overwritten:""):"↑ none")+'<div class="ns">'+(b?"↓ f"+b.frag+" v"+b.v+" applied"+(fin(t.apply_s)?" · apply "+t.apply_s.toFixed(2)+"s":""):t.full_push?"↓ applied in the round (no per-fragment record yet)":"↓ no BCAST applied yet")+"</div>"+
        '<div class="ns">frag ['+(t.versions||[]).join(" ")+"]</div>"}}}

return{render:render,kpis:kpis,table:table,whyNoSpare:whyNoSpare,healthWhy:healthWhy,spNow:spNow,overdueText:overdueText,
  toggleVersions:toggleVersions,renderElasticSwimlane:renderElasticSwimlane,
  _layout:function(){return L?L.g:null},_matrixHost:function(){return L&&L.fmHost?L.fmHost.id||null:null},_showVersions:function(){return showVersions}};
})();
