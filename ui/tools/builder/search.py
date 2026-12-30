"""The search index: every word of every <article>, packed small. ui/theme/search.js reads it in the browser."""
import html, re, unicodedata


def words(text):
    """The words of a text for the search, and the words with a hyphen again as one word: "k-means" -> [k, means], [kmeans].
    ui/theme/search.js splits what the reader types in the same way."""
    text = re.sub("[\u0300-\u036f]", "", unicodedata.normalize("NFKD", text.lower()))
    single, joined = [], []
    for run in re.findall("[a-z0-9]+(?:[-\u2010-\u2013'\u2019][a-z0-9]+)*", text):
        bits = re.findall("[a-z0-9]+", run)
        single += bits
        joined += ["".join(bits)] if len(bits) > 1 else []
    return single, joined


# Too common to say anything about a page: not in the index, and left out of what the reader types.
STOP = set("a an and are as at be by can do does for from how if in is it its not of on or so that the this to vs we what when why with you".split())
CODE = [chr(c) for c in range(35, 126) if c != 92]  # 90 signs that need no escape in a JSON string


def text_words(body):
    """word -> level of the <article> text of a page: 0, 1, 2 for a word that is used 1 or 2, 3 to 9, or 10 times and more,
    plus 3 if it is in a heading. And the set of words that are there only as a joined word."""
    art = " ".join(re.findall(r"<article[^>]*>(.*?)</article>", body, re.S))
    art = re.sub(r'<(script|style)\b.*?</\1>|<pre class="mermaid">.*?</pre>|<(div|span) class="math">.*?</\2>', " ", art, flags=re.S)
    plain = lambda h: html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"</?(a|b|i|em|strong|code|span|tspan|sub|sup)\b[^>]*>", "", h)))
    heads = set(sum(words(" ".join(plain(h) for h in re.findall(r"<h[1-6]\b[^>]*>(.*?)</h[1-6]>", art, re.S))), []))
    single, joined = words(plain(art))
    count = {}
    for w in single + joined:
        if 2 <= len(w) <= 20 and w not in STOP and not w.isdigit():
            count[w] = count.get(w, 0) + 1
    return {w: (n > 2) + (n > 9) + 3 * (w in heads) for w, n in count.items()}, set(joined) - set(single)


def search_index(rows, bodies):
    """The data of search.js. `words` holds all words in order. `at` holds for each word the rows that have it: one number
    for each row, (step from the row before) * 6 + level, written with CODE: the last sign of a number is one of the first 45,
    the signs before it are from the last 45. Most numbers take one sign."""
    at, only_joined = {}, {}
    for i, r in enumerate(rows):
        levels, joined = text_words(bodies.get(r[2], "") if r[3] else "")
        for w, level in levels.items():
            at.setdefault(w, []).append((i, level))
            only_joined[w] = only_joined.get(w, True) and w in joined

    def pack(hits):
        out, last = "", 0
        for i, level in hits:
            n, last = (i - last) * 6 + level, i
            sign = CODE[n % 45]
            while n >= 45:
                n //= 45
                sign = CODE[45 + n % 45] + sign
            out += sign
        return out
    # a joined word that one page has is left out: bbFind then looks for its parts
    order = sorted(w for w in at if len(at[w]) > 1 or not only_joined[w])
    return dict(rows=rows, stop=sorted(STOP), words=" ".join(order), at=" ".join(pack(at[w]) for w in order))
