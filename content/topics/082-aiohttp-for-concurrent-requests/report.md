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
- "1k requests take 7 seconds, pretty nice! How about 10k?" — 10k fails: "responses are <_GatheringFuture finished exception=ClientOSError(24, 'Cannot connect to host localhost:8080 [Too many open files]')>"
- "How many files are too many? I checked with python resource module and it seems like it's around 1024. How can we bypass this? Primitive way is just increasing limit of open files. But this is probably not the good way to go. Much better way is just adding some synchronization in your client limiting number of concurrent requests it can process."
- "I'm going to do this by adding asyncio.Semaphore() with max tasks of 1000."
- "10k requests with semaphore takes 23 seconds and returns some exceptions but overall it's pretty nice!"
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
