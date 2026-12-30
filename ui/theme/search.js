
/* bbFind(text): the pages for what the reader typed, best first. BBI is made by search_index() in ui/tools/builder/search.py. */
(function(){
var W=BBI.words.split(' '),AT=BBI.at.split(' '),R,STOP=Object.create(null);BBI.stop.forEach(function(w){STOP[w]=1});
function runs(s){return s.toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g,'').match(/[a-z0-9]+(?:[-\u2010-\u2013'\u2019][a-z0-9]+)*/g)||[]}
function whole(run){return run.replace(/[^a-z0-9]/g,'')}
function words(s){var o=[];runs(s).forEach(function(x){var b=x.match(/[a-z0-9]+/g);o=o.concat(b);if(b.length>1)o.push(whole(x))});return o}
function level(w,part){ /* row -> [level, is the whole word] for the words that are w, or (part) start with w */
 var lo=0,hi=W.length,got={};while(lo<hi){var m=(lo+hi)>>1;if(W[m]<w)lo=m+1;else hi=m}
 for(;lo<W.length&&(W[lo]===w||part&&W[lo].indexOf(w)===0);lo++){var full=W[lo]===w,n=0,row=0;
  for(var i=0;i<AT[lo].length;i++){var c=AT[lo].charCodeAt(i);c-=c>92?36:35;
   if(c>44){n=n*45+c-45;continue}
   n=n*45+c;row+=Math.floor(n/6);var v=n%6;n=0;
   if(!got[row]||!got[row][1]&&(full||v>got[row][0]))got[row]=[v,full]}}
 return got}
function best(list,w){var b=0;list.forEach(function(x){if(x===w)b=2;else if(!b&&x.indexOf(w)===0)b=1});return b}
function find(want){ /* row number -> {s: points, t: only in the text, m: only in the middle of a word} for rows with every word */
 var hard=want.filter(function(w){return w.length>1&&!/^\d+$/.test(w)}),out={};if(!hard.length)hard=want;
 var text=want.map(function(w){return level(w,w.length>2)});
 R.forEach(function(r,i){var s=0,t=true,m=false;
  for(var k=0;k<want.length;k++){var w=want[k],small=hard.indexOf(w)<0,b=best(r.t,w),p=b===2?100:b&&(w.length>1||want.length<2)?60:0,x=text[k][i];
   if(p){t=false;if(small&&want.length>1)p=30}
   if(x)p+=(4+x[0]%3*4+(x[0]>2?20:0))/(x[1]?1:2);
   if(best(r.c,w))p+=10;
   if(!p&&w.length>2&&r.l.indexOf(w)>=0){p=1;m=true;t=false}
   if(!p&&!small)return;
   s+=p}
  if(!t)s+=20*Math.min(1,want.length/r.n);  /* a title with little else in it */
  out[i]={s:s+2*r.k,t:t,m:m}});
 return out}
window.bbFind=function(text){
 R=R||BBI.rows.map(function(r){return {t:words(r[0]),c:words(r[1].split(' · ')[0]),l:r[0].toLowerCase(),n:runs(r[0]).length||1,k:r[3]}});
 var all=runs(text).map(whole),want=all.filter(function(w){return !STOP[w]});if(!want.length)want=all;if(!want.length)return {rows:[],total:0};
 var got=find(want);if(!Object.keys(got).length)got=find(want=runs(text).join(' ').match(/[a-z0-9]+/g));
 if(want.length>1&&want.length<4){var one=find([want.join('')]);for(var i in one){one[i].s*=want.length;if(!one[i].m&&(!got[i]||one[i].s>got[i].s))got[i]=one[i]}} /* "k means" finds k-means */
 /* written pages, then upcoming ones; after both, the titles that have a word only in the middle of another word */
 var rank=function(i){return (got[i].m?2:0)+(R[i].k?0:1)};
 var ids=Object.keys(got).map(Number).sort(function(a,b){return rank(a)-rank(b)||got[b].s-got[a].s||a-b});
 var up=ids.filter(function(i){return !R[i].k&&!got[i].m}),n=0; up=up.slice(0,Math.max(8,40-(ids.length-up.length))); /* keep places for upcoming lessons in a long list */
 var show=ids.filter(function(i){return up.indexOf(i)>=0||(R[i].k||got[i].m)&&n++<40-up.length});
 return {rows:show.map(function(i){return BBI.rows[i].concat(got[i].t?1:0)}),total:ids.length}}
})();
