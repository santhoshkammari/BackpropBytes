// Search the built site for real words and check what a reader gets.
//
// Usage: node ui/tools/check_search.js _site
//
// - the page that teaches a word is among the first ten (WANT: if you rename such a page, change its line)
// - a word inside a page is enough; pages to read come before upcoming lessons; "lora" does not start with "Exploration"
// - data.js, which every page loads, holds only the sidebar, and no page loads the index before the reader searches
const fs = require("fs"), path = require("path"), vm = require("vm"), zlib = require("zlib");
if (process.argv.length !== 3) { console.error("Usage: node ui/tools/check_search.js _site"); process.exit(2); }
const site = process.argv[2], bad = [];
const read = f => fs.readFileSync(path.join(site, f), "utf8");
const win = {};
win.window = win;
vm.runInNewContext(read("search.js"), win);

const WANT = {
  "svm": "notes/support-vector-machines.html", "k-means": "notes/clustering.html", "kmeans": "notes/clustering.html",
  "k means": "notes/clustering.html", "tf-idf": "notes/text-pipeline-from-raw-text-to-features.html",
  "backpropagation": "notes/backpropagation.html", "adam": "notes/ml-optimization.html", "python": "notes/python-basics.html",
  "what is an svm": "notes/support-vector-machines.html", "Decision Tree": "notes/decision-trees.html",
};
const WORDS = [...Object.keys(WANT), "lora", "dropout", "kv cache", "gradient descent", "naive bayes", "transf", "heavy-ball"];
for (const word of WORDS) {
  const { rows, total } = win.bbFind(word), first = rows[0];
  if (!rows.length) { bad.push(`"${word}": no match`); continue; }
  if (WANT[word] && !rows.slice(0, 10).some(r => r[2] === WANT[word])) bad.push(`"${word}": ${WANT[word]} is not in the first ten; first is ${first[2]}`);
  if (!first[3]) bad.push(`"${word}": the first result is an upcoming lesson: ${first[0]}`);
  if (rows.length > 40 || total < rows.length) bad.push(`"${word}": ${rows.length} rows, ${total} in total`);
  console.log(`${word}: ${total}, first "${first[0]}"`);
}
// "Exploration" has "lora" in the middle: every real hit must stand above it
const lora = win.bbFind("lora").rows.map(r => /\blora/i.test(r[0]) || r[4] === 1);
if (lora.indexOf(false) >= 0 && lora.lastIndexOf(true) > lora.indexOf(false)) bad.push('"lora": a title with "lora" in the middle of a word stands above a real hit');
// words that JavaScript objects know by themselves must count as words
if (win.bbFind("python constructor").total > 100) bad.push('"python constructor": "constructor" is not used');
for (const none of ["zzzz", "", " !! "]) if (win.bbFind(none).rows.length) bad.push(`"${none}" finds something`);

const kb = (f, zip) => Math.round((zip ? zlib.gzipSync(read(f)).length : Buffer.byteLength(read(f))) / 1000);
console.log(`data.js ${kb("data.js")} kB; search.js ${kb("search.js")} kB, ${kb("search.js", true)} kB packed`);
if (/var (IDX|GRAPH|BBI)=/.test(read("data.js"))) bad.push("data.js holds more than the sidebar");
if (kb("search.js", true) > 700) console.log("::warning::search.js is over 700 kB packed. Think of a smaller index: leave out words that a page uses once, if many pages have them.");
for (const f of fs.readdirSync(site).filter(f => f.endsWith(".html")))
  if (/<script[^>]*search\.js/.test(read(f))) bad.push(`${f} loads search.js before the reader searches`);
console.log(bad.join("\n") + `\nchecked ${WORDS.length} searches, ${bad.length} problems`);
process.exit(bad.length ? 1 : 0);
