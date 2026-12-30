
function bbGraphErr(m){var l=document.querySelector('.glegend');if(l&&!l.querySelector('.gerr')){var p=document.createElement('p');p.className='gerr';p.style.color='var(--ink)';p.textContent='The graph could not load: '+m;l.appendChild(p)}}
window.addEventListener('error',function(e){bbGraphErr(e.message||'script error')});
if(typeof ForceGraph==='undefined')bbGraphErr('graph library missing');
function bbGraphStart(){
var root=document.documentElement.getAttribute('data-root')||'';
function dark(){return document.documentElement.getAttribute('data-theme')!=='light'}
var PD=['#f87f4a','#fabd2f','#b8bb26','#8ec07c','#83a598','#d3869b','#fe8019','#fb4934','#ebdbb2','#689d6a','#d79921','#458588','#b16286'];
var PL=['#9d3c13','#b57614','#79740e','#427b58','#076678','#8f3f71','#af3a03','#9d0006','#3c3836','#427b58','#b57614','#076678','#8f3f71'];
var el=document.getElementById('graph');
var data={nodes:GRAPH.nodes.map(function(n){return Object.assign({},n)}),links:GRAPH.links.map(function(l){return {source:l[0],target:l[1],seq:!!l[2]}})};
/* start each page beside its section, each section beside its part and the parts on a circle: then few lines cross and the picture is the same on each visit */
var STEP=[200,55,18],kids={},by={};data.nodes.forEach(function(n){by[n.id]=n});
data.links.forEach(function(l){if(!l.seq)(kids[l.source]=kids[l.source]||[]).push(by[l.target])});
(function place(n,x,y,a,open){n.x=x;n.y=y;var ks=kids[n.id]||[];ks.forEach(function(c,i){
 var b=a+open*((i+.5)/ks.length-.5);place(c,x+STEP[n.k]*Math.cos(b),y+STEP[n.k]*Math.sin(b),b,Math.PI*(n.k?.7:1.1))})})(by.root,0,0,Math.PI/2,2*Math.PI);
var css={};function cols(){var c=getComputedStyle(document.documentElement);['fg','bg','dot'].forEach(function(k){css[k]=c.getPropertyValue('--'+k).trim()})}cols();
var calm=matchMedia('(prefers-reduced-motion: reduce)').matches; /* then work out the layout first and draw it once */
var G=ForceGraph()(el).warmupTicks(calm?300:0).cooldownTicks(calm?0:Infinity).cooldownTime(5000).graphData(data).backgroundColor('rgba(0,0,0,0)')
 .nodeRelSize(3).nodeVal(function(n){return [14,7,3,1][n.k]})
 .nodeColor(function(n){var d=dark(),pal=d?PD:PL,c=pal[(n.g||0)%pal.length];return n.k===3&&!n.d?css.dot:c})
 .nodeLabel(function(n){return n.n+(n.k===3?(n.r?' · '+n.r:''):'')})
 .linkColor(function(l){var d=dark();return l.seq?(d?'rgba(235,219,178,.06)':'rgba(40,40,40,.07)'):(d?'rgba(248,127,74,.20)':'rgba(157,60,19,.20)')})
 .onNodeClick(function(n){location.href=root+n.u})
 .onRenderFramePost(names);
/* names of the dots, parts first: below the dot, else above it, else not at all, so that no name lies on another one */
var big=data.nodes.slice().sort(function(a,b){return a.k-b.k});
function names(ctx,s){var used=[],small=el.clientWidth<500?.8:1;ctx.textAlign='center';ctx.lineJoin='round';ctx.lineWidth=4/s;ctx.strokeStyle=css.bg;ctx.fillStyle=css.fg;
 big.forEach(function(n){if(n.x===undefined||n.k===2&&s<2.2||n.k===3&&s<4)return;
  var f=[20*small,18*small,11,10][n.k]/s,t=n.n.length>34?n.n.slice(0,32)+'…':n.n,gap=[11,8,5,3][n.k]+3/s; /* the size of the dot, and 3 px */
  ctx.font=f+(n.k<2?'px "Instrument Serif", Georgia, serif':'px "IBM Plex Mono", ui-monospace, monospace');
  var w=ctx.measureText(t).width/2;
  [n.y+gap+f,n.y-gap].some(function(y){
   if(used.some(function(u){return n.x-w<u[2]&&n.x+w>u[0]&&y-f<u[3]&&y+f/4>u[1]}))return false;
   used.push([n.x-w,y-f,n.x+w,y+f/4]);ctx.globalAlpha=n.k===3&&!n.d?.75:1;ctx.strokeText(t,n.x,y);ctx.fillText(t,n.x,y);return true})});
 ctx.globalAlpha=1}
/* dots push only what is near: a push over the whole picture would spread it until the dots are too small to see */
G.d3Force('charge').strength(function(n){return [-60,-60,-26,-12][n.k]}).distanceMax(120);G.d3Force('link').distance(function(l){return STEP[l.source.k]||18});
function fit(){G.width(el.clientWidth).height(el.clientHeight)}new ResizeObserver(fit).observe(el);
document.addEventListener('bb-theme',function(){cols();G.nodeColor(G.nodeColor()).linkColor(G.linkColor())});
/* on the front page a finger scrolls the page, not the graph */
if(el.closest('.fig')&&matchMedia('(pointer:coarse)').matches)G.enableZoomInteraction(false).enablePanInteraction(false).enableNodeDrag(false);
[80,1800].forEach(function(t){setTimeout(function(){G.zoomToFit(t&&!calm?600:0,20)},t)});
}
if(typeof GRAPH!=='undefined')bbGraphStart();else document.addEventListener('DOMContentLoaded',bbGraphStart);
