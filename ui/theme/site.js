
(function(){
var root=document.documentElement.getAttribute('data-root')||'';
/* ---- theme: the site is dark for everyone, there is no toggle ---- */
function th(){return 'dark'}
window.BBMERMAID=function(){var d=true;return {startOnLoad:false,securityLevel:'strict',theme:'base',flowchart:{useMaxWidth:false,htmlLabels:true},sequence:{useMaxWidth:false},class:{useMaxWidth:false},state:{useMaxWidth:false},er:{useMaxWidth:false},gantt:{useMaxWidth:false},journey:{useMaxWidth:false},mindmap:{useMaxWidth:false},timeline:{useMaxWidth:false},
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
 var part=NAV.filter(function(p){return abs(p.u)===here||p.y&&abs(p.y)===here||abs(p.x)===here||p.s.some(function(s){return s[1].some(has)})})[0];
 side.innerHTML=!part?NAV.map(function(p){return link(p.u,p.t,'lk')}).join('')+link('experts/index.html','Experts','lk'):
  link('index.html#parts','← all parts','lk back')+link(part.u,part.t,'lk pt')+(part.y?link(part.y,'Full syllabus','lk'):'')+link(part.x,'Experts','lk')+
  part.s.map(function(s){return '<details'+(s[1].some(has)?' open':'')+'><summary>'+e(s[0])+'</summary><ul>'+s[1].map(function(t){
   return '<li>'+(t[4]?'<details'+(has(t)?' open':'')+'><summary>'+e(t[1])+'</summary><ul>'+[['Overview',t[2]]].concat(t[4]).map(function(x){return '<li>'+link(x[1],x[0])+'</li>'}).join('')+'</ul></details>':
    t[2]?link(t[2],t[1]):'<span>'+e(t[1])+'</span>')+'</li>'}).join('')+'</ul></details>'}).join('');
 var c=side.querySelector('.cur');if(c){if(at)c.setAttribute('aria-current','true');side.scrollTop=c.offsetTop-side.clientHeight/2}
 var m=document.getElementById('menu'),isOpen=function(){return document.body.classList.contains('navopen')};
 var nav=function(o){document.body.classList.toggle('navopen',o);m.setAttribute('aria-expanded',o)};
 m.addEventListener('click',function(){nav(!isOpen())});
 document.addEventListener('keydown',function(ev){if(ev.key==='Escape'&&isOpen()){nav(false);m.focus()}});
 side.addEventListener('click',function(ev){if(ev.target.closest('a'))nav(false)});
}
/* ---- an address that ends in #place opens the tab and the closed list that the place is in; with no place, the first tab ---- */
var tabs=document.querySelectorAll('.tab');
function reveal(ev){var t=document.getElementById(location.hash.slice(1)),d=t&&t.closest('details'),on=t?t.closest('.tab'):tabs[0];
 if(on)tabs.forEach(function(x){x.classList.toggle('off',x!==on);var a=document.querySelector('.tabs a[href="#'+x.id+'"]');
  if(x===on)a.setAttribute('aria-current','true');else a.removeAttribute('aria-current')});
 if(d)d.open=true;if(t&&(d||ev&&on))t.scrollIntoView()}
reveal();addEventListener('popstate',reveal);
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
})();
