# 082 — aiohttp for concurrent requests

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

aiohttp is the async HTTP client: the equivalent of `requests` but driven by the event loop. A single `aiohttp.ClientSession` is the primary interface — it stores cookies and shares the event loop and connections for all requests. Each request is a coroutine: `async with session.get(url) as response: await response.text()`. Many requests run concurrently with `asyncio.gather`, which schedules all of them and returns all results as a list. The quantitative evidence is clear: fetching 10 URLs synchronously took 2 minutes 45.54 seconds; fetching them with aiohttp took 3.48 seconds — "In synchronous client they would be blocking and waiting, your machine would simply stay idle for this time. Async client does not waste time, when something is delayed it simply does something else." At extreme scale you must limit parallel connections: 10k requests without a limit hit `OSError: [Errno 24] Too many open files`; `asyncio.Semaphore` caps the concurrency and makes 10k in 23 seconds and 100k in about 54 seconds.

---

## Deep reads

### Source 1: Pawel HM — making 1 million requests with aiohttp
**URL:** https://pawelmhm.github.io/asyncio/python/aiohttp/2016/04/22/asyncio-aiohttp.html
**Author:** Pawel HM

- "Aiohttp recommends to use ClientSession as primary interface to make requests. ClientSession allows you to store cookies between requests and keeps objects that are common for all requests (event loop, connection and other things). Session needs to be closed after using it."
- "On my machine running above synchronous client took 2:45.54 minutes. My async code looks just like above code samples above. How long will async client take? On my machine it took 0:03.48 seconds."
- "It is interesting that it took exactly as long as longest delay from my server. If you look into messages printed by client script you can see how great async HTTP client is. Some responses had 0 delay but others got 3 seconds delay. In synchronous client they would be blocking and waiting, your machine would simply stay idle for this time."

<figure class="dg">
<svg viewBox="0 0 480 378" role="img" aria-label="Six example requests with delays of 0 to 3 seconds. Sync runs them one after another, so the total is the sum, 11 seconds. Async starts all at once, so the total is the longest delay, 3 seconds. Measured in the article: sync 2:45.54, async 0:03.48."><title>Six example requests with delays of 0 to 3 seconds. Sync runs them one after another, so the total is the sum, 11 seconds. Async starts all at once, so the total is the longest delay, 3 seconds. Measured in the article: sync 2:45.54, async 0:03.48.</title><desc>Example delays of 0 to 3 s: sync pays the sum of all waits, async pays only the longest one.</desc>
<text class="h" x="20" y="20">Sync: one after another</text><text class="s wa" x="466" y="20" text-anchor="end">total = sum = 11 s</text>
<text class="s" x="20" y="43">req 1</text><rect class="bxa" x="70" y="30" width="72" height="16"/>
<text class="s" x="20" y="63">req 2</text><rect class="bxa" x="142" y="50" width="36" height="16"/>
<text class="s" x="20" y="83">req 3</text><rect class="bxa" x="178" y="70" width="108" height="16"/>
<text class="s" x="20" y="103">req 4</text><rect class="bxa" x="286" y="90" width="36" height="16"/>
<text class="s" x="20" y="123">req 5</text><rect class="bxa" x="322" y="110" width="108" height="16"/>
<text class="s" x="20" y="143">req 6</text><rect class="bxa" x="430" y="130" width="36" height="16"/>
<text class="h" x="20" y="180">Async: all start at once</text><text class="s ok" x="466" y="180" text-anchor="end">total = longest = 3 s</text>
<text class="s" x="20" y="203">req 1</text><rect class="bxo" x="70" y="190" width="72" height="16"/>
<text class="s" x="20" y="223">req 2</text><rect class="bxo" x="70" y="210" width="36" height="16"/>
<text class="s" x="20" y="243">req 3</text><rect class="bxo" x="70" y="230" width="108" height="16"/>
<text class="s" x="20" y="263">req 4</text><rect class="bxo" x="70" y="250" width="36" height="16"/>
<text class="s" x="20" y="283">req 5</text><rect class="bxo" x="70" y="270" width="108" height="16"/>
<text class="s" x="20" y="303">req 6</text><rect class="bxo" x="70" y="290" width="36" height="16"/>
<path class="ln dash" d="M178,186 V312"/>
<path class="ln" d="M70,326 H466 M70,322 V330 M178,322 V330 M286,322 V330 M394,322 V330"/>
<text class="s m" x="70" y="342" text-anchor="middle">0 s</text><text class="s m" x="178" y="342" text-anchor="middle">3 s</text><text class="s m" x="286" y="342" text-anchor="middle">6 s</text><text class="s m" x="394" y="342" text-anchor="middle">9 s</text>
<text class="s m" x="20" y="368">Measured: sync 2:45.54, async 0:03.48</text>
</svg>
<figcaption>Example delays of 0 to 3 s: sync pays the sum of all waits, async pays only the longest one.</figcaption>
</figure>

- "1k requests take 7 seconds, pretty nice! How about 10k?" — 10k fails: "responses are <_GatheringFuture finished exception=ClientOSError(24, 'Cannot connect to host localhost:8080 [Too many open files]')>"
- "How many files are too many? I checked with python resource module and it seems like it's around 1024. How can we bypass this? Primitive way is just increasing limit of open files. But this is probably not the good way to go. Much better way is just adding some synchronization in your client limiting number of concurrent requests it can process."
- "I'm going to do this by adding asyncio.Semaphore() with max tasks of 1000."
- "10k requests with semaphore takes 23 seconds and returns some exceptions but overall it's pretty nice!"

<figure class="dg">
<svg viewBox="0 0 480 326" role="img" aria-label="Open connections at once. Without a limit, 10,000 requests open 10,000 connections, far over the open-file limit of about 1024, and fail with Errno 24. With Semaphore(1000), at most 1,000 are open and the rest wait their turn."><title>Open connections at once. Without a limit, 10,000 requests open 10,000 connections, far over the open-file limit of about 1024, and fail with Errno 24. With Semaphore(1000), at most 1,000 are open and the rest wait their turn.</title><desc>Every open connection is an open file; the semaphore keeps the count under the limit (the 10,000 bar is cut).</desc>
<text class="s m" x="10" y="24">open connections at once</text>
<path class="ln" d="M60,40 V250 H460"/>
<text class="s m" x="54" y="254" text-anchor="end">0</text><text class="s m" x="54" y="166" text-anchor="end">500</text><text class="s m" x="54" y="79" text-anchor="end">1000</text>
<rect class="bxw" x="110" y="40" width="80" height="210"/>
<polygon class="fb" points="106,96 194,90 194,104 106,110"/>
<path class="ln" d="M106,96 L194,90 M106,110 L194,104"/>
<text class="s" x="150" y="190" text-anchor="middle">10,000</text>
<rect class="bxo" x="290" y="75" width="80" height="175"/>
<text class="s" x="330" y="170" text-anchor="middle">1,000</text>
<path class="lw dash" d="M60,71 H460"/><text class="s wa" x="200" y="62">open-file limit ≈ 1024</text>
<text class="s" x="150" y="270" text-anchor="middle">no limit</text><text class="s mono" x="330" y="270" text-anchor="middle">Semaphore(1000)</text>
<text class="s wa" x="150" y="288" text-anchor="middle">OSError: Errno 24</text><text class="s ok" x="330" y="288" text-anchor="middle">rest wait their turn</text>
<text class="s m" x="20" y="314">With the limit: 10k in 23 s, 1M in 9 min.</text>
</svg>
<figcaption>Every open connection is an open file; the semaphore keeps the count under the limit (the 10,000 bar is cut).</figcaption>
</figure>

- "100k... 53.86user 1.58system 0:55.53elapsed 99%CPU"
- "1 000 000 requests finished in 9 minutes. It means average request per minute rate of 111 111."

### Source 2: Eric's playground — making async http requests with python-aiohttp
**URL:** https://ericplayground.com/2018/10/17/making-async-http-requests-with-python-aiohttp/
**Author:** Eric's playground

- "Aiohttp recommends to use ClientSession as primary interface to make requests. ClientSession allows you to store cookies between requests and keeps objects that are common for all requests."
- "After you open client session you can use it to make requests. This is where another asynchronous operation starts, downloading request."
- The pattern:
  ```python
  async def hello(url: str):
      async with ClientSession() as session:
          async with session.get(url) as response:
              response = await response.text()
  ```
- Multiple URLs with asyncio.gather: "Notice usage of asyncio.gather(), this collects bunch of Future objects in one place and waits for all of them to finish."
- "Fetch all responses within one Client session, keep connection alive for all requests."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="asyncio.gather starts fetch(url1), fetch(url2) and fetch(url3). All three use one ClientSession, which keeps cookies and kept-alive connections to the server. gather returns the results as a list in the same order."><title>asyncio.gather starts fetch(url1), fetch(url2) and fetch(url3). All three use one ClientSession, which keeps cookies and kept-alive connections to the server. gather returns the results as a list in the same order.</title><desc>Many request coroutines share one session and its connections; gather waits for all and keeps their order.</desc>
<defs><marker id="d105a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d105b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="14" width="300" height="44" rx="5"/><text class="mono" x="170" y="41" text-anchor="middle">asyncio.gather(...)</text>
<path class="lo" d="M320,36 H338" marker-end="url(#d105b)"/>
<rect class="bxo" x="340" y="14" width="120" height="44" rx="5"/><text class="mono" x="400" y="34" text-anchor="middle">[r1, r2, r3]</text><text class="s m" x="400" y="51" text-anchor="middle">same order</text>
<path class="ln" d="M85,58 V94" marker-end="url(#d105a)"/>
<path class="ln" d="M240,58 V94" marker-end="url(#d105a)"/>
<path class="ln" d="M310,58 L393,94" marker-end="url(#d105a)"/>
<rect class="bx" x="20" y="96" width="130" height="34" rx="5"/><text class="s mono" x="85" y="117" text-anchor="middle">fetch(url1)</text>
<rect class="bx" x="175" y="96" width="130" height="34" rx="5"/><text class="s mono" x="240" y="117" text-anchor="middle">fetch(url2)</text>
<rect class="bx" x="330" y="96" width="130" height="34" rx="5"/><text class="s mono" x="395" y="117" text-anchor="middle">fetch(url3)</text>
<path class="ln" d="M85,132 V154" marker-start="url(#d105a)" marker-end="url(#d105a)"/>
<path class="ln" d="M240,132 V154" marker-start="url(#d105a)" marker-end="url(#d105a)"/>
<path class="ln" d="M395,132 V154" marker-start="url(#d105a)" marker-end="url(#d105a)"/>
<rect class="bxa" x="20" y="156" width="440" height="48" rx="5"/><text x="240" y="176" text-anchor="middle">one ClientSession</text><text class="s m" x="240" y="194" text-anchor="middle">cookies, kept-alive connections</text>
<path class="ln" d="M240,206 V230" marker-start="url(#d105a)" marker-end="url(#d105a)"/>
<rect class="bx" x="160" y="232" width="160" height="32" rx="5"/><text x="240" y="253" text-anchor="middle">server</text>
<text class="s m" x="20" y="288">Session closed once at the end (async with).</text>
</svg>
<figcaption>Many request coroutines share one session and its connections; gather waits for all and keeps their order.</figcaption>
</figure>

### Source 3: YouTube Real Python — async/await and aiohttp
**URL:** https://www.youtube.com/watch?v=KZpzuTHRUsQ
**Author:** Real Python (Mahas)

- "In synchronous code, every function call blocks..." "10 requests take 20 seconds total... Now look at the right card, asynchronous. You start all 10 requests at the same time. While one request is waiting for a response, Python works on the others. 10 requests still take 2 seconds total, not 20."
- "Aiohttp is the async equivalent of the requests library. We define fetch_url as a coroutine. Inside, we use async with session.get of URL. This sends the HTTP request without blocking. We await response.text to get the body."
- "If you have 10 URLs each taking 1 second, gather fetches all 10 in approximately 1 second total. This is the exact pattern used in web scrapers, API aggregators, and microservice clients."
- "You can check 100 URLs in the time it normally takes to check one. This is a real production tool. Monitoring systems, uptime checkers, and CI pipelines all work this way."
- "Your challenge, build an async rate limiter. Step one, create a semaphore with a trio.Semaphore of n. Step two, use async with semaphore inside your fetch coroutine. Step three, the semaphore limits concurrent requests to n at a time."
- "This is a real pattern. APIs have rate limits. Databases have connection limits. trio.Semaphore is how you respect those limits while still running as fast as possible."

## The single fact

aiohttp + asyncio turns a sequential HTTP fetch into concurrent IO: a shared ClientSession, `async with session.get()` per request, `asyncio.gather` for many, and `asyncio.Semaphore` to bound concurrency when the delay-and-wait is replaced by doing something else.

## Source list

1. `pawel-benchmark.md` — the benchmark: 2:45.54 min sync vs :03.48 s async, semaphore limiter, 1M requests in 9 minutes
2. `eric-aiohttp.md` — the standard pattern: ClientSession, async with, await response.text(), asyncio.gather
3. `youtube-async-requests.md` — the event loop pattern, gather, and the rate-limiting semaphore
