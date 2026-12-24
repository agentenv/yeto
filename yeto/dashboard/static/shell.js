// Yeto Dashboard — Unified UI Helpers (YetoUI) & 6-Workspace Offline Shell (YetoShell).
// Concatenated inside the single <script> block before tables.js / sft.js / topology*.js / app.js.
// Safe under browser DOM (including file://) and minimal Node DOM stubs.

var YetoUI=(function(){
"use strict";
var ISLAND_PAL=["var(--i0)","var(--i1)","var(--i2)","var(--i3)","var(--i4)","var(--i5)","var(--i6)","var(--i7)"];
var ISLAND_HEX=["#5b8def","#e08245","#2db5a3","#9b7bf0","#d96b9a","#c9a23b","#4bb574","#4da6c9"];
var SEQ_STOPS=[[43,76,126],[47,116,156],[46,161,163],[108,196,140],[200,220,112],[243,201,91]];

var STATUS_MAP={
  ok:"healthy",healthy:"healthy",running:"healthy",active:"healthy",live:"healthy",up:"healthy",sampling:"healthy",training:"healthy",
  starting:"starting",booting:"starting",init:"starting",warming:"starting",loading:"starting",reloading:"starting",
  waiting:"waiting",idle:"waiting",backlog_full:"waiting",draining:"waiting",moving:"waiting",paused:"waiting",
  degraded:"degraded",warn:"degraded",warning:"degraded",straggler:"degraded",slow:"degraded",fallback:"degraded",r2_fallback:"degraded",partial:"degraded",
  stale:"stale",quiet:"stale",overdue:"stale",stuck:"stale",
  lost:"lost",failed:"lost",error:"lost",dead:"lost",abandoned:"lost",recovery:"lost",evicted:"lost",preempted:"lost",crash:"lost",
  stopped:"stopped",down:"stopped",left:"stopped",removed:"stopped",retired:"stopped",off:"stopped",
  finished:"finished",done:"finished",completed:"finished"
};
var STATUS_META={
  healthy:{cls:"ok",tone:"good",dot:"g"},
  starting:{cls:"wn",tone:"warn",dot:"y"},
  waiting:{cls:"wn",tone:"warn",dot:"y"},
  degraded:{cls:"wn",tone:"warn",dot:"y"},
  stale:{cls:"bd",tone:"bad",dot:"r"},
  lost:{cls:"bd",tone:"bad",dot:"r"},
  stopped:{cls:"mu",tone:"muted",dot:"m"},
  finished:{cls:"mu",tone:"muted",dot:"m"}
};

function esc(s){return String(s==null?"":s).replace(/[&<>"']/g,function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]})}

// Unified status vocabulary: healthy | starting | waiting | degraded | stale | lost | stopped | finished
function status(raw){
  var norm=String(raw==null?"":raw).trim().toLowerCase().replace(/[\s-]+/g,"_");
  var key=STATUS_MAP[norm]||null;
  var known=!!key;
  if(!key){
    if(norm.indexOf("fail")>=0||norm.indexOf("lost")>=0||norm.indexOf("err")>=0)key="lost";
    else if(norm.indexOf("stale")>=0||norm.indexOf("overdue")>=0)key="stale";
    else if(norm.indexOf("wait")>=0||norm.indexOf("drain")>=0)key="waiting";
    else if(norm.indexOf("start")>=0||norm.indexOf("boot")>=0||norm.indexOf("load")>=0)key="starting";
    else if(norm.indexOf("finish")>=0||norm.indexOf("done")>=0)key="finished";
    else if(norm.indexOf("stop")>=0||norm.indexOf("left")>=0)key="stopped";
    else if(norm.indexOf("degrad")>=0||norm.indexOf("fallback")>=0||norm.indexOf("warn")>=0)key="degraded";
    else key="stopped";
  }
  var meta=STATUS_META[key];
  var label=known||norm?key:"no data";
  return {
    key:key,label:label,cls:meta.cls,tone:meta.tone,dot:meta.dot,known:known,raw:raw,
    toString:function(){return label}
  };
}

function statusBadge(raw,extraText,title){
  var st=status(raw);
  var txt=extraText?String(extraText):st.label;
  return '<span class="st '+st.cls+' '+st.key+'"'+(title?' title="'+esc(title)+'"':"")+'><i></i>'+esc(txt)+'</span>';
}

function infoBtn(text,label){
  if(!text)return "";
  return '<button type="button" class="info-btn" data-info="'+esc(text)+'" aria-label="'+esc(label||"More info")+'" title="'+esc(text)+'">&#9432;</button>';
}

function islandColor(index,asHex){
  var i=Math.abs(parseInt(index,10)||0)%ISLAND_PAL.length;
  return asHex?ISLAND_HEX[i]:ISLAND_PAL[i];
}

// Continuous sequential color ramp for ordinal series (e.g. policy versions v0..vN)
function seqColor(index,total){
  var n=Math.max(1,total||1);
  var t=n<=1?0.5:Math.max(0,Math.min(1,index/(n-1)));
  var pos=t*(SEQ_STOPS.length-1),lo=Math.floor(pos),hi=Math.min(SEQ_STOPS.length-1,lo+1),f=pos-lo;
  var a=SEQ_STOPS[lo],b=SEQ_STOPS[hi];
  var r=Math.round(a[0]+(b[0]-a[0])*f),g=Math.round(a[1]+(b[1]-a[1])*f),bl=Math.round(a[2]+(b[2]-a[2])*f);
  return "#"+((1<<24)|(r<<16)|(g<<8)|bl).toString(16).slice(1);
}

var api={status:status,statusBadge:statusBadge,infoBtn:infoBtn,islandColor:islandColor,seqColor:seqColor,
  ISLAND_PAL:ISLAND_PAL,ISLAND_HEX:ISLAND_HEX,VOCAB:["healthy","starting","waiting","degraded","stale","lost","stopped","finished"]};
if(typeof window!=="undefined")window.YetoUI=api;
return api;
})();

var YetoShell=(function(){
"use strict";
var VIEWS=["overview","islands","sync","training","cost","ops"];
var ANCHOR_VIEW={
  overview:"overview",topoBox:"overview",alertBox:"overview",rNodes:"overview",
  islands:"islands",island:"islands",detailsH:"islands",async:"islands",rounds:"islands",util:"islands",rlDist:"islands",nodes:"islands",spotBox:"islands",aFlipBox:"islands",fleetBox:"islands",
  sync:"sync",syncHero:"sync",syncerBox:"sync",
  training:"training",rFleet:"training",rFleetH:"training",
  cost:"cost",rCost:"cost",rCostH:"cost",rCostK:"cost",
  ops:"ops",events:"ops",brkBox:"ops",aDispBox:"ops",aPoolBox:"ops",cmds:"ops",unused:"ops"
};

var curView="overview";
var visibleMap={overview:true,islands:true,sync:true,training:true,cost:true,ops:true};
var showAll=false;
var drawerOpen=false;
var redrawFns=[];
var scopeFns=[];
var dirtyViews={};
var initialized=false;
var resizeTimer=null;
var lastHashSet=null;
var lastIssues=[];

function hasDoc(){return typeof document!=="undefined"&&document&&typeof document.getElementById==="function"}
function $(id){return hasDoc()?document.getElementById(id):null}
function qsa(root,sel){return root&&typeof root.querySelectorAll==="function"?Array.prototype.slice.call(root.querySelectorAll(sel)):[]}
function esc(s){return String(s==null?"":s).replace(/[&<>"']/g,function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]})}
function fin(v){return typeof v==="number"&&isFinite(v)}
function hasClassList(el){return !!(el&&el.classList&&typeof el.classList.toggle==="function")}

function normalizeView(v){
  var s=String(v||"").trim().toLowerCase();
  if(s==="island")return "islands";
  return VIEWS.indexOf(s)>=0?s:null;
}

function firstVisibleView(){
  for(var i=0;i<VIEWS.length;i++)if(visibleMap[VIEWS[i]]!==false)return VIEWS[i];
  return "overview";
}

function parseHash(raw){
  var h=String(raw==null?(typeof location!=="undefined"&&location?location.hash||"":""):raw).replace(/^#/,"").trim();
  if(!h)return {view:"overview",island:null,focus:null};
  var qIdx=h.indexOf("?"),path=qIdx>=0?h.slice(0,qIdx):h,qs=qIdx>=0?h.slice(qIdx+1):"";
  var params={};
  if(qs){
    qs.split("&").forEach(function(pair){
      var eq=pair.indexOf("=");
      var k=eq>=0?pair.slice(0,eq):pair,val=eq>=0?pair.slice(eq+1):"";
      try{k=decodeURIComponent(k);val=decodeURIComponent(val)}catch(e){}
      if(k)params[k]=val;
    });
  }
  var clean=path.replace(/^\/+/,"");
  var parts=clean?clean.split("/"):[];
  var head=parts[0]||"overview";
  // Preserve legacy sft range hash (#range=6) without hijacking view
  if(/^range=/.test(head))return {view:curView||"overview",island:null,focus:null,legacyRange:true};
  if(head==="island"||head==="islands"){
    var isl=parts[1]!=null&&parts[1]!==""?parts[1]:(params.island||null);
    if(isl!=null){try{isl=decodeURIComponent(isl)}catch(e){}}
    return {view:"islands",island:isl,focus:params.focus||null};
  }
  var direct=normalizeView(head);
  if(direct)return {view:direct,island:params.island||null,focus:params.focus||null};
  if(ANCHOR_VIEW[head]){
    return {view:ANCHOR_VIEW[head],island:null,focus:head==="brkBox"?"breakers":head};
  }
  return {view:"overview",island:null,focus:null};
}

function buildHash(view,opts){
  opts=opts||{};
  if(view==="islands"&&opts.island!=null&&opts.island!==""){
    return "#/island/"+encodeURIComponent(String(opts.island));
  }
  var base="#/"+view;
  if(opts.focus)base+="?focus="+encodeURIComponent(String(opts.focus));
  return base;
}

function setHash(h){
  if(typeof location==="undefined"||!location)return;
  if(location.hash===h)return;
  lastHashSet=h;
  try{location.hash=h}catch(e){}
}

function markAllDirty(){
  VIEWS.forEach(function(v){dirtyViews[v]=true});
}

function flushRedraw(view,reason){
  if(!dirtyViews[view]&&reason!=="resize"&&reason!=="showAll"&&reason!=="force")return;
  delete dirtyViews[view];
  for(var i=0;i<redrawFns.length;i++){
    try{redrawFns[i](view,reason||"view")}catch(e){}
  }
  if(typeof YetoTbl!=="undefined"&&YetoTbl&&typeof YetoTbl.hint==="function"){
    try{YetoTbl.hint()}catch(e){}
  }
}

function syncSftMode(){
  if(!hasDoc()||!document.body||!hasClassList(document.body))return;
  var sr=$("sftRoot"),rr=$("rlRoot");
  var isSft=!!(sr&&!sr.hidden&&(!rr||rr.hidden));
  document.body.classList.toggle("is-sft",isSft);
}

function syncAnchors(){
  var nav=$("islandAnchors");if(!nav)return;
  var links=qsa(nav,"a[data-target]");
  var any=false;
  links.forEach(function(a){
    var id=a.getAttribute?a.getAttribute("data-target"):null;
    var tgt=id?$(id):null;
    var vis=!!(tgt&&!tgt.hidden);
    if(a)a.hidden=!vis;
    if(vis)any=true;
  });
  nav.hidden=!any;
}

function applyViewDom(){
  syncSftMode();
  if(hasDoc()&&document.body&&hasClassList(document.body)){
    document.body.classList.toggle("show-all",showAll);
  }
  var views=hasDoc()?qsa(document,".view[data-view]"):[];
  views.forEach(function(el){
    var v=el.getAttribute?el.getAttribute("data-view"):null;
    if(!v)return;
    var enabled=visibleMap[v]!==false;
    var active=showAll?enabled:(v===curView&&enabled);
    el.hidden=!active;
    if(hasClassList(el)){
      el.classList.toggle("view-active",active);
      el.classList.toggle("view-empty",!enabled);
    }
  });
  var tabsWrap=$("viewTabs");
  var tabs=tabsWrap?qsa(tabsWrap,"[data-view]"):[];
  tabs.forEach(function(btn){
    var v=btn.getAttribute?btn.getAttribute("data-view"):null;
    var enabled=visibleMap[v]!==false;
    var on=!showAll&&v===curView&&enabled;
    btn.hidden=!enabled;
    if(btn.setAttribute)btn.setAttribute("aria-selected",on?"true":"false");
    if(hasClassList(btn))btn.classList.toggle("on",on);
  });
  var sab=$("showAllBtn");
  if(sab){
    if(sab.setAttribute)sab.setAttribute("aria-pressed",showAll?"true":"false");
    sab.textContent=showAll?"Show tabbed workspaces":"Show all sections";
  }
  syncAnchors();
}

function selectIslandInScope(id){
  if(id==null||id==="")return;
  var want=String(id);
  var alts=[want,"i"+want,want.replace(/^i/,"")];
  var sw=$("islSw");
  if(sw){
    var btns=qsa(sw,"button");
    for(var i=0;i<btns.length;i++){
      var b=btns[i];
      var k=(b.dataset&&b.dataset.k)||(b.getAttribute&&b.getAttribute("data-k"));
      if(k&&alts.indexOf(String(k))>=0){
        var already=b.getAttribute&&b.getAttribute("aria-selected")==="true";
        if(!already&&typeof b.onclick==="function"){try{b.onclick()}catch(e){}}
        else if(!already&&typeof b.click==="function"){try{b.click()}catch(e){}}
        break;
      }
    }
  }
  for(var j=0;j<scopeFns.length;j++){try{scopeFns[j](want)}catch(e){}}
}

function applyFocus(focus){
  if(!focus)return;
  var f=String(focus);
  if(f==="breakers"||f==="brkBox"){
    var bb=$("brkBox");if(bb)bb.hidden=false;
    if(typeof YetoBrk!=="undefined"&&YetoBrk&&typeof YetoBrk.open==="function"){try{YetoBrk.open()}catch(e){}}
    var det=$("brkDet");if(det)det.open=true;
    if(bb&&typeof bb.scrollIntoView==="function"){try{bb.scrollIntoView({block:"start"})}catch(e){}}
    return;
  }
  var tgt=$(f);
  if(tgt&&typeof tgt.scrollIntoView==="function"){try{tgt.scrollIntoView({block:"start"})}catch(e){}}
}

function goView(view,opts){
  opts=opts||{};
  var v=normalizeView(view)||"overview";
  if(visibleMap[v]===false)v=firstVisibleView();
  var changed=v!==curView;
  curView=v;
  if(showAll&&!opts.keepShowAll)showAll=false;
  applyViewDom();
  if(!opts.silent)setHash(buildHash(v,opts));
  if(v==="islands"&&opts.island!=null)selectIslandInScope(opts.island);
  if(changed||dirtyViews[v])flushRedraw(v,changed?"tab":"dirty");
  if(opts.focus)applyFocus(opts.focus);
  return v;
}

function setTabsVisible(map){
  if(!map||typeof map!=="object")return;
  var keys=Object.keys(map);
  for(var i=0;i<keys.length;i++){
    var v=normalizeView(keys[i]);
    if(v)visibleMap[v]=!!map[keys[i]];
  }
  if(visibleMap[curView]===false)curView=firstVisibleView();
  applyViewDom();
}

function sparkSvg(vals){
  if(typeof vals==="string")return vals;
  if(!Array.isArray(vals))return "";
  var pts=[];
  for(var i=0;i<vals.length;i++)if(fin(vals[i]))pts.push([i,vals[i]]);
  if(pts.length<2)return "";
  var lo=Infinity,hi=-Infinity;
  pts.forEach(function(p){if(p[1]<lo)lo=p[1];if(p[1]>hi)hi=p[1]});
  var W=48,H=16,span=Math.max(1,vals.length-1);
  var d=pts.map(function(p,idx){
    var x=(p[0]*W/span).toFixed(1);
    var y=(hi===lo?H/2:H-2-(p[1]-lo)*(H-4)/(hi-lo)).toFixed(1);
    return (idx?"L":"M")+x+","+y;
  }).join("");
  var last=pts[pts.length-1];
  var lx=(last[0]*W/span).toFixed(1),ly=(hi===lo?H/2:H-2-(last[1]-lo)*(H-4)/(hi-lo)).toFixed(1);
  return '<svg class="hs-spark" viewBox="0 0 '+W+' '+H+'" aria-hidden="true"><path d="'+d+'" fill="none" stroke="var(--accent)" stroke-width="1.4"/><circle cx="'+lx+'" cy="'+ly+'" r="1.8" fill="var(--accent)"/></svg>';
}

function toneDot(tone){
  if(!tone)return "";
  var m={ok:"g",good:"g",healthy:"g",wn:"y",warn:"y",warning:"y",starting:"y",waiting:"y",degraded:"y",bd:"r",bad:"r",stale:"r",lost:"r",mu:"m",muted:"m",stopped:"m",finished:"m"}[String(tone).toLowerCase()];
  return m?'<i class="dot '+m+'"></i>':"";
}

function setHealth(stats,issues){
  syncSftMode();
  var host=$("hsStats");
  if(host&&Array.isArray(stats)){
    host.innerHTML=stats.slice(0,5).map(function(it){
      if(!it)return "";
      if(Array.isArray(it))it={label:it[0],value:it[1],sub:it[2],tone:it[3]};
      var viewAttr=it.view?' data-goview="'+esc(it.view)+'"':"";
      var cls="hs-item"+(it.view?" hs-click":"");
      var valHtml=it.html!=null?String(it.html):esc(it.value==null?"—":it.value);
      return '<div class="'+cls+'"'+viewAttr+(it.title?' title="'+esc(it.title)+'"':"")+'>'+
        toneDot(it.tone)+
        (it.label?'<span class="hs-lbl">'+esc(it.label)+'</span>':"")+
        '<span class="hs-val">'+valHtml+'</span>'+
        (it.spark?sparkSvg(it.spark):"")+
        (it.sub?'<span class="hs-sub">'+esc(it.sub)+'</span>':"")+
        '</div>';
    }).join("");
  }
  if(issues!==undefined){
    var items=[],count=0,worst=2,rawHtml=null;
    if(Array.isArray(issues)){
      items=issues;count=items.length;
      items.forEach(function(a){
        var s=fin(a&&a.sev)?a.sev:(a&&a.level==="error"?0:a&&a.level==="warn"?1:2);
        if(s<worst)worst=s;
      });
    }else if(issues&&typeof issues==="object"){
      items=Array.isArray(issues.items)?issues.items:[];
      count=fin(issues.count)?issues.count:items.length;
      worst=fin(issues.worstSev)?issues.worstSev:(count?1:2);
      if(typeof issues.html==="string")rawHtml=issues.html;
    }
    lastIssues=items;
    var btn=$("issueBtn");
    if(btn){
      var bcls="btn issue-btn "+(count===0?"ok":worst===0?"bd":worst===1?"wn":"");
      btn.className=bcls.trim();
      btn.innerHTML=(count>0?(worst===0?"&#9888; ":"&#9679; "):"&#10003; ")+count+" issue"+(count===1?"":"s");
    }
    var cntEl=$("alertDrawerCount");
    if(cntEl)cntEl.textContent=count?count+" total":"all clear";
    var body=$("alertDrawerBody");
    if(body){
      if(rawHtml!=null){
        body.innerHTML=rawHtml||'<div class="empty">No active alerts or issues.</div>';
      }else if(!items.length){
        body.innerHTML='<div class="empty">No active alerts or issues.</div>';
      }else{
        body.innerHTML=items.map(function(a){
          if(typeof a==="string")return '<div class="drawer-row">'+a+'</div>';
          var sev=fin(a.sev)?a.sev:(a.level==="error"?0:a.level==="warn"?1:2);
          var scls=sev===0?"bd":sev===1?"wn":"mu";
          var slbl=["critical","warning","info"][sev]||"info";
          var act="";
          if(a.rule==="breaker"||a.rule==="guard_drops"||a.rule==="breaker_check"||a.focus==="breakers"){
            act=' <a href="#/ops?focus=breakers" class="brkjump" data-go-breakers="1">Open Breakers &rarr;</a>';
          }else if(a.rule==="flips_floor"&&a.island!=null){
            act=' <a href="#/island/'+esc(a.island)+'" class="brkjump" data-go-island="'+esc(a.island)+'" data-go-focus="aFlipBox">MXFP4 flips &rarr;</a>';
          }
          return '<div class="drawer-row"><div class="dr-head"><span class="st '+scls+'"><i></i>'+slbl+'</span> <b>'+esc(a.title||a.rule||"Alert")+'</b>'+
            (a.count>1?' <span class="tag">&times;'+esc(a.count)+'</span>':"")+act+'</div>'+
            (a.detail?'<div class="dr-det">'+esc(a.detail)+'</div>':"")+'</div>';
        }).join("");
      }
    }
  }
}

function openDrawer(){
  drawerOpen=true;
  var d=$("alertDrawer"),b=$("alertBackdrop"),btn=$("issueBtn");
  if(d)d.hidden=false;
  if(b)b.hidden=false;
  if(btn&&btn.setAttribute)btn.setAttribute("aria-expanded","true");
}

function closeDrawer(){
  drawerOpen=false;
  var d=$("alertDrawer"),b=$("alertBackdrop"),btn=$("issueBtn");
  if(d)d.hidden=true;
  if(b)b.hidden=true;
  if(btn&&btn.setAttribute)btn.setAttribute("aria-expanded","false");
}

function toggleDrawer(){if(drawerOpen)closeDrawer();else openDrawer()}

function closeGear(){
  var m=$("gearMenu"),b=$("gearBtn");
  if(m)m.hidden=true;
  if(b&&b.setAttribute)b.setAttribute("aria-expanded","false");
}

function toggleGear(){
  var m=$("gearMenu"),b=$("gearBtn");
  if(!m)return;
  var open=m.hidden;
  m.hidden=!open;
  if(b&&b.setAttribute)b.setAttribute("aria-expanded",open?"true":"false");
}

function closeInfoPop(){
  var p=$("infoPop");if(p)p.hidden=true;
}

function showInfoPop(trigger,text){
  var p=$("infoPop");if(!p||!text)return;
  p.textContent=text;
  p.hidden=false;
  if(trigger&&typeof trigger.getBoundingClientRect==="function"&&p.style){
    var r=trigger.getBoundingClientRect();
    var vw=typeof window!=="undefined"&&window.innerWidth?window.innerWidth:1280;
    var vh=typeof window!=="undefined"&&window.innerHeight?window.innerHeight:800;
    var left=Math.max(12,Math.min(vw-372,r.left));
    var top=r.bottom+6;
    if(top+120>vh)top=Math.max(12,r.top-90);
    p.style.left=Math.round(left)+"px";
    p.style.top=Math.round(top)+"px";
  }
}

// P-b no-orphan grid balancing: when visible.length % cols === 1, span last item across 1 / -1
function balanceGrid(container,cols){
  var el=typeof container==="string"?$(container):container;
  if(!el)return {total:0,cols:cols||1,spanned:false};
  var kids=[];
  var raw=el.children||[];
  for(var i=0;i<raw.length;i++){
    var ch=raw[i];
    if(ch&&!ch.hidden)kids.push(ch);
  }
  // Clear prior orphan-full first so computed CSS grid tracks reflect natural columns
  kids.forEach(function(ch){
    if(hasClassList(ch))ch.classList.remove("orphan-full");
    if(ch.style&&ch.style.gridColumn==="1 / -1")ch.style.gridColumn="";
  });
  var c=cols;
  if(typeof getComputedStyle==="function"&&el&&el.nodeType===1){
    try{
      var gtc=String(getComputedStyle(el).gridTemplateColumns||"").trim();
      var tracks=gtc?gtc.split(/\s+/).filter(function(t){return /^\d+(?:\.\d+)?px$/.test(t)&&parseFloat(t)>0}):[];
      if(tracks.length>=1)c=tracks.length;
    }catch(e){}
  }
  if(!(c>=1)){
    var w=el.clientWidth||(typeof window!=="undefined"&&window.innerWidth?window.innerWidth:1280);
    c=w>=1280?3:w>=760?2:1;
  }
  var spanned=false;
  if(c>=2&&kids.length>=1&&kids.length%c===1){
    var last=kids[kids.length-1];
    if(hasClassList(last))last.classList.add("orphan-full");
    if(last.style)last.style.gridColumn="1 / -1";
    spanned=true;
  }
  return {total:kids.length,cols:c,spanned:spanned};
}

function setShowAll(on){
  showAll=!!on;
  applyViewDom();
  markAllDirty();
  if(showAll)flushRedraw(curView,"showAll");
  else flushRedraw(curView,"tab");
}

function registerRedraw(fn){
  if(typeof fn!=="function")return;
  if(redrawFns.indexOf(fn)<0)redrawFns.push(fn);
}

function onScopeSelect(fn){
  if(typeof fn!=="function")return;
  if(scopeFns.indexOf(fn)<0)scopeFns.push(fn);
}

function markDirty(){
  markAllDirty();
}

function closestEl(node,test){
  var cur=node;
  while(cur){
    if(test(cur))return cur;
    cur=cur.parentNode||cur.parent||null;
  }
  return null;
}

function bindEvents(){
  if(initialized||!hasDoc())return;
  initialized=true;

  var tabs=$("viewTabs");
  if(tabs&&typeof tabs.addEventListener==="function"){
    tabs.addEventListener("click",function(e){
      var t=closestEl(e&&e.target,function(n){return n&&n.getAttribute&&n.getAttribute("data-view")});
      if(!t)return;
      goView(t.getAttribute("data-view"));
    });
  }

  var hs=$("hsStats");
  if(hs&&typeof hs.addEventListener==="function"){
    hs.addEventListener("click",function(e){
      var t=closestEl(e&&e.target,function(n){return n&&n.getAttribute&&n.getAttribute("data-goview")});
      if(!t)return;
      goView(t.getAttribute("data-goview"));
    });
  }

  var ib=$("issueBtn");
  if(ib&&typeof ib.addEventListener==="function")ib.addEventListener("click",function(){toggleDrawer()});
  var dc=$("alertDrawerClose");
  if(dc&&typeof dc.addEventListener==="function")dc.addEventListener("click",function(){closeDrawer()});
  var db=$("alertBackdrop");
  if(db&&typeof db.addEventListener==="function")db.addEventListener("click",function(){closeDrawer()});

  var dbody=$("alertDrawerBody");
  if(dbody&&typeof dbody.addEventListener==="function"){
    dbody.addEventListener("click",function(e){
      var t=closestEl(e&&e.target,function(n){return n&&n.getAttribute&&(n.getAttribute("data-go-breakers")||n.getAttribute("data-go-island")||n.getAttribute("data-brk"))});
      if(!t)return;
      if(e&&e.preventDefault)e.preventDefault();
      closeDrawer();
      if(t.getAttribute("data-go-breakers")||t.getAttribute("data-brk")){
        goView("ops",{focus:"breakers"});
      }else if(t.getAttribute("data-go-island")!=null){
        goView("islands",{island:t.getAttribute("data-go-island"),focus:t.getAttribute("data-go-focus")||null});
      }
    });
  }

  var nb=$("navBrk");
  if(nb&&typeof nb.addEventListener==="function"){
    nb.addEventListener("click",function(e){if(e&&e.preventDefault)e.preventDefault();goView("ops",{focus:"breakers"})});
  }

  var gb=$("gearBtn");
  if(gb&&typeof gb.addEventListener==="function"){
    gb.addEventListener("click",function(e){if(e&&e.stopPropagation)e.stopPropagation();toggleGear()});
  }
  var sab=$("showAllBtn");
  if(sab&&typeof sab.addEventListener==="function"){
    sab.addEventListener("click",function(){setShowAll(!showAll);closeGear()});
  }
  var pb=$("printBtn");
  if(pb&&typeof pb.addEventListener==="function"){
    pb.addEventListener("click",function(){closeGear();if(typeof window!=="undefined"&&typeof window.print==="function")window.print()});
  }

  var sw=$("islSw");
  if(sw&&typeof sw.addEventListener==="function"){
    sw.addEventListener("click",function(e){
      var b=closestEl(e&&e.target,function(n){return n&&n.getAttribute&&n.getAttribute("data-k")});
      if(!b)return;
      var k=b.getAttribute("data-k");
      if(curView==="islands"&&k)setHash(buildHash("islands",{island:k}));
    });
  }

  if(typeof document.addEventListener==="function"){
    document.addEventListener("click",function(e){
      var target=e&&e.target;
      var infoTrigger=closestEl(target,function(n){return n&&n.getAttribute&&n.getAttribute("data-info")});
      if(infoTrigger){
        if(e&&e.preventDefault)e.preventDefault();
        if(e&&e.stopPropagation)e.stopPropagation();
        showInfoPop(infoTrigger,infoTrigger.getAttribute("data-info"));
        return;
      }
      var inPop=closestEl(target,function(n){return n&&n.id==="infoPop"});
      if(!inPop)closeInfoPop();
      var inGear=closestEl(target,function(n){return n&&(n.id==="gearMenu"||n.id==="gearBtn")});
      if(!inGear)closeGear();
    });
    document.addEventListener("keydown",function(e){
      if(e&&e.key==="Escape"){closeDrawer();closeGear();closeInfoPop()}
    });
  }

  if(typeof window!=="undefined"&&typeof window.addEventListener==="function"){
    window.addEventListener("hashchange",function(){
      var h=typeof location!=="undefined"&&location?location.hash||"":"";
      if(h&&h===lastHashSet){lastHashSet=null;return}
      var parsed=parseHash(h);
      if(!parsed.legacyRange)goView(parsed.view,{island:parsed.island,focus:parsed.focus,silent:true});
    });
    window.addEventListener("resize",function(){
      markAllDirty();
      clearTimeout(resizeTimer);
      resizeTimer=setTimeout(function(){flushRedraw(curView,"resize")},150);
    });
  }

  var init=parseHash();
  curView=init.view||"overview";
  markAllDirty();
  applyViewDom();
  if(init.focus)applyFocus(init.focus);
}

bindEvents();

var api={
  VIEWS:VIEWS,
  goView:goView,
  currentView:function(){return curView},
  setTabsVisible:setTabsVisible,
  setHealth:setHealth,
  openDrawer:openDrawer,
  closeDrawer:closeDrawer,
  toggleDrawer:toggleDrawer,
  isDrawerOpen:function(){return drawerOpen},
  registerRedraw:registerRedraw,
  markDirty:markDirty,
  balanceGrid:balanceGrid,
  setShowAll:setShowAll,
  isShowAll:function(){return showAll},
  syncAnchors:syncAnchors,
  onScopeSelect:onScopeSelect,
  parseHash:parseHash,
  _issues:function(){return lastIssues}
};
if(typeof window!=="undefined")window.YetoShell=api;
return api;
})();
