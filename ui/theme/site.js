
(function(){
var root=document.documentElement.getAttribute('data-root')||'';
/* ---- theme ---- */
function th(){return document.documentElement.getAttribute('data-theme')==='light'?'light':'dark'}
var tb=document.getElementById('theme');
function lab(){if(tb)tb.setAttribute('aria-label',th()==='dark'?'Switch to light theme':'Switch to dark theme')}lab();
if(tb)tb.addEventListener('click',function(){var n=th()==='dark'?'light':'dark';document.documentElement.setAttribute('data-theme',n);
 try{localStorage.setItem('bb-theme',n)}catch(e){}lab();document.dispatchEvent(new CustomEvent('bb-theme',{detail:n}));
 if(document.querySelector('.mermaid,pre.mermaid'))location.reload()});
window.BBMERMAID=function(){var d=th()==='dark';return {startOnLoad:false,securityLevel:'strict',theme:'base',flowchart:{useMaxWidth:false,htmlLabels:true},sequence:{useMaxWidth:false},class:{useMaxWidth:false},state:{useMaxWidth:false},er:{useMaxWidth:false},gantt:{useMaxWidth:false},journey:{useMaxWidth:false},mindmap:{useMaxWidth:false},timeline:{useMaxWidth:false},
 themeVariables:{fontFamily:'"IBM Plex Mono",ui-monospace,monospace',fontSize:'13px',darkMode:d,background:d?'#0c0e12':'#f4eee2',
 primaryColor:d?'#13161c':'#ded5c2',primaryTextColor:d?'#ebdbb2':'#282828',primaryBorderColor:d?'#2c323c':'#bdae93',
 secondaryColor:d?'#1a1e24':'#e3dbc9',tertiaryColor:d?'#13161c':'#ece4d4',lineColor:d?'#928374':'#665c54',textColor:d?'#ebdbb2':'#282828',
 mainBkg:d?'#13161c':'#ded5c2',nodeBorder:d?'#2c323c':'#bdae93',clusterBkg:d?'#101318':'#ece4d4',clusterBorder:d?'#2c323c':'#bdae93',
 edgeLabelBackground:d?'#0c0e12':'#f4eee2',actorBkg:d?'#13161c':'#ded5c2',actorBorder:'#f87f4a',noteBkgColor:d?'#1a1e24':'#e3dbc9',noteTextColor:d?'#ebdbb2':'#282828'}}};
/* a page that is not in the sidebar (a deep dive) names the place it belongs to */
var at=document.documentElement.getAttribute('data-nav'),here=at?abs(at):location.pathname.replace(/\/index\.html$/,'/');
function abs(u){var a=document.createElement('a');a.href=root+u;return a.pathname.replace(/\/index\.html$/,'/')}
function e(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;')}
/* ---- sidebar: the part that this page is in; on a page outside the parts, the list of parts ---- */
var side=document.getElementById('side');
if(side){
 var link=function(u,t,c){return '<a href="'+root+u+'" class="'+(c||'')+(abs(u)===here?' cur" aria-current="page':'')+'">'+e(t)+'</a>'};
 var has=function(t){return t[2]&&abs(t[2])===here||(t[4]||[]).some(function(x){return abs(x[1])===here})};
 var part=NAV.filter(function(p){return abs(p.u)===here||p.y&&abs(p.y)===here||p.s.some(function(s){return s[1].some(has)})})[0];
 side.innerHTML=!part?NAV.map(function(p){return link(p.u,p.t,'lk')}).join(''):
  link('index.html#parts','← all parts','lk back')+link(part.u,part.t,'lk pt')+(part.y?link(part.y,'Full syllabus','lk'):'')+
  part.s.map(function(s){return '<details'+(s[1].some(has)?' open':'')+'><summary>'+e(s[0])+'</summary><ul>'+s[1].map(function(t){
   return '<li>'+(t[4]?'<details'+(has(t)?' open':'')+'><summary>'+e(t[1])+'</summary><ul>'+[['Overview',t[2]]].concat(t[4]).map(function(x){return '<li>'+link(x[1],x[0])+'</li>'}).join('')+'</ul></details>':
    t[2]?link(t[2],t[1]):'<span>'+e(t[1])+'</span>')+'</li>'}).join('')+'</ul></details>'}).join('');
 var c=side.querySelector('.cur');if(c){if(at)c.setAttribute('aria-current','true');c.scrollIntoView({block:'center'})}
 var m=document.getElementById('menu'),isOpen=function(){return document.body.classList.contains('navopen')};
 var nav=function(o){document.body.classList.toggle('navopen',o);m.setAttribute('aria-expanded',o)};
 m.addEventListener('click',function(){nav(!isOpen())});
 document.addEventListener('keydown',function(ev){if(ev.key==='Escape'&&isOpen()){nav(false);m.focus()}});
 side.addEventListener('click',function(ev){if(ev.target.closest('a'))nav(false)});
}
/* ---- on this page ---- */
var toc=document.getElementById('toc');
if(toc){var hs=[].slice.call(document.querySelectorAll('main h2[id], main h3[id]'));
 if(hs.length<2){var ly=document.querySelector('.layout');if(ly)ly.classList.add('notoc');toc.remove()}
 else{toc.innerHTML='<b>On this page</b>'+hs.map(function(x){return '<a class="'+(x.tagName==='H3'?'l3':'')+'" href="#'+x.id+'">'+e(x.textContent)+'</a>'}).join('');
  var ls=toc.querySelectorAll('a');addEventListener('scroll',function(){var k=0;hs.forEach(function(x,i){if(x.getBoundingClientRect().top<120)k=i});
   ls.forEach(function(a,i){a.classList.toggle('on',i===k)})},{passive:true})}}
/* ---- say a short message to a screen reader ---- */
var live=document.createElement('div');live.className='vh';live.setAttribute('role','status');document.body.appendChild(live);
/* ---- copy button on code ---- */
document.querySelectorAll('article pre>code').forEach(function(c){
 var p=c.parentNode,w=document.createElement('div'),b=document.createElement('button');
 w.className='codewrap';b.className='copy';b.type='button';b.textContent='copy';b.setAttribute('aria-label','Copy code');
 p.parentNode.insertBefore(w,p);w.appendChild(b);w.appendChild(p);
 function said(t){b.textContent=t;b.classList.add('on');live.textContent=t;setTimeout(function(){b.textContent='copy';b.classList.remove('on');live.textContent=''},1800)}
 function byHand(){ /* no clipboard access: select the code, so that the reader can still copy it */
  var g=getSelection(),x=document.createRange(),ok=false;x.selectNodeContents(c);g.removeAllRanges();g.addRange(x);
  try{ok=document.execCommand('copy')}catch(err){}if(ok)g.removeAllRanges();said(ok?'copied':'selected')}
 b.addEventListener('click',function(){var t=c.textContent.replace(/\n$/,'');
  if(navigator.clipboard&&navigator.clipboard.writeText)navigator.clipboard.writeText(t).then(function(){said('copied')},byHand);else byHand()})});
/* ---- wide things scroll in their own box, also with the arrow keys ---- */
window.bbScroll=function(){
 document.querySelectorAll('span.math').forEach(function(m){var b=m.closest('p,li,dd,summary,h2,h3,h4,figcaption');
  if(b&&b.clientWidth)m.classList.toggle('wide',[].some.call(m.querySelectorAll('.katex-base'),function(x){return x.offsetWidth>b.clientWidth}))});
 document.querySelectorAll('article pre,article table,figure.dg,div.math,span.math.wide').forEach(function(x){
  if(x.scrollWidth>x.clientWidth+1)x.tabIndex=0;else x.removeAttribute('tabindex')})};
addEventListener('load',bbScroll);addEventListener('resize',bbScroll);document.addEventListener('toggle',bbScroll,true);
/* ---- search: search.js (the words of every page and bbFind) is loaded when the reader opens the search box ---- */
var q=document.getElementById('q'),box=document.getElementById('sres'),asked=false;
function load(){if(asked)return;asked=true;var s=document.createElement('script');s.src=root+'search.js?v=BUILD';
 s.onload=function(){if(box.style.display==='block')run()};
 s.onerror=function(){asked=false;s.remove();if(q.value.trim())say('The search did not load. Type again to retry.')};
 document.head.appendChild(s)}
function say(t){box.innerHTML='<p>'+t+'</p>';box.style.display='block';live.textContent=t}
function run(){if(!q.value.trim()){box.style.display='none';live.textContent='';return}
 if(!window.bbFind){say('Loading the search…');return load()}
 var f=bbFind(q.value),n=f.rows.length;if(!n)return say('No match');
 box.innerHTML=f.rows.map(function(x){return '<a href="'+root+x[2]+'"'+(x[3]?'':' class="up"')+'>'+e(x[0])+'<small>'+e(x[1])+(x[4]?' · in the text':'')+'</small></a>'}).join('')+
  (f.total>n?'<p>'+(f.total-n)+' more. Add a word to narrow the list.</p>':'');
 box.scrollTop=0;box.style.display='block';live.textContent=f.total+(f.total===1?' result':' results')}
if(q){q.addEventListener('input',run);q.addEventListener('focus',function(){load();run()});
 q.addEventListener('keydown',function(ev){if(ev.key==='Enter'){var a=box.querySelector('a[href]');if(a)location.href=a.href}});
 document.addEventListener('click',function(ev){if(!ev.target.closest('.sbox'))box.style.display='none'});
 document.addEventListener('keydown',function(ev){if(ev.key==='/'&&document.activeElement!==q){ev.preventDefault();q.focus()}if(ev.key==='Escape'){box.style.display='none';q.blur()}})}
/* ---- the graph on the front page ---- */
var cv=document.getElementById('bg');
var cx0=cv&&cv.getContext&&cv.getContext('2d');
if(cx0&&window.GRAPH){var cx=cx0,W,H,dpr=window.devicePixelRatio||1,P=[],L=[];
 var nodes=GRAPH.nodes.filter(function(n){return n.k<3||n.d});var ix={};nodes.forEach(function(n,i){ix[n.id]=i});
 GRAPH.links.forEach(function(l){if(l[0] in ix&&l[1] in ix)L.push([ix[l[0]],ix[l[1]]])});
 var K=1;function size(){W=cv.clientWidth;H=cv.clientHeight;K=Math.min(1,Math.sqrt(W*H)/520);cv.width=W*dpr;cv.height=H*dpr;cx.setTransform(dpr,0,0,dpr,0,0)}size();addEventListener('resize',function(){var w=W||1,h=H||1;size();P.forEach(function(p){p.x*=W/w;p.y*=H/h});if(still)step()});
 nodes.forEach(function(n,i){P.push({x:Math.random()*W,y:Math.random()*H,vx:0,vy:0,k:n.k,g:n.g})});
 var col,fgc,t=0;function cols(){var cs=getComputedStyle(document.documentElement);col=cs.getPropertyValue('--rule').trim()||'#f87f4a';fgc=cs.getPropertyValue('--fg').trim()||'#ebdbb2'}cols();
 document.addEventListener('bb-theme',function(){cols();if(still)step()});
 function step(){t++;var cxm=W/2,cym=H/2;
  for(var i=0;i<P.length;i++){var a=P[i];for(var j=i+1;j<P.length;j++){var b=P[j],dx=a.x-b.x,dy=a.y-b.y,d2=dx*dx+dy*dy+.01;if(d2<9000){var f=14*K*K/d2;a.vx+=dx*f;a.vy+=dy*f;b.vx-=dx*f;b.vy-=dy*f}}
   a.vx+=(cxm-a.x)*.006;a.vy+=(cym-a.y)*.008}
  L.forEach(function(l){var a=P[l[0]],b=P[l[1]],dx=b.x-a.x,dy=b.y-a.y,d=Math.sqrt(dx*dx+dy*dy)||1,f=(d-(a.k===0?90:a.k===1?55:28)*K)*.004;a.vx+=dx/d*f*d*.1;a.vy+=dy/d*f*d*.1;b.vx-=dx/d*f*d*.1;b.vy-=dy/d*f*d*.1});
  P.forEach(function(p,i){p.vx*=.82;p.vy*=.82;p.x+=p.vx+Math.sin(t/90+i)*.08;p.y+=p.vy+Math.cos(t/110+i)*.08;p.x=Math.max(10,Math.min(W-10,p.x));p.y=Math.max(10,Math.min(H-10,p.y))});
  cx.clearRect(0,0,W,H);cx.strokeStyle=fgc;cx.globalAlpha=.16;cx.lineWidth=1;cx.beginPath();
  L.forEach(function(l){var a=P[l[0]],b=P[l[1]];cx.moveTo(a.x,a.y);cx.lineTo(b.x,b.y)});cx.stroke();
  P.forEach(function(p){cx.globalAlpha=p.k<2?.95:.7;cx.fillStyle=p.k<2?col:fgc;cx.beginPath();cx.arc(p.x,p.y,p.k===0?5:p.k===1?3.6:p.k===2?2.2:1.7,0,7);cx.fill()});cx.globalAlpha=1;
  if(t>=240)still=true; /* about 4 seconds, then the picture stands still */
  if(!still)requestAnimationFrame(step)}
 var still=matchMedia('(prefers-reduced-motion: reduce)').matches;if(still){for(var s=0;s<300;s++)step()}else step()}
})();
