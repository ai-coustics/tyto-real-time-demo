"""Drive the demo page in headless Chrome over CDP: start a call, screenshot, hang up.

Start Chrome first (a wav as the microphone; see HANDOFF.md for the flags), then:
  .venv/bin/python tools/cdp.py '[["nav", "http://localhost:7860/?dev"], ["wait", 2], ["shot", "/tmp/a.png"]]'
Chrome's echo canceller mutes the fake microphone while the agent speaks, so use
tools/caller.py for anything that needs speech over the agent.
"""
import asyncio, base64, json, sys, urllib.request
import websockets

PORT = 9333
steps = json.loads(sys.argv[1])  # [["eval", js] | ["wait", s] | ["shot", name] | ["size", w, h, mobile]]

async def main():
    tabs = json.load(urllib.request.urlopen(f"http://localhost:{PORT}/json"))
    page = next(t for t in tabs if t["type"] == "page")
    async with websockets.connect(page["webSocketDebuggerUrl"], max_size=50_000_000) as ws:
        n = 0
        async def call(method, **params):
            nonlocal n; n += 1
            await ws.send(json.dumps({"id": n, "method": method, "params": params}))
            while True:
                m = json.loads(await ws.recv())
                if m.get("id") == n:
                    return m.get("result", m)
        await call("Runtime.enable")
        await call("Network.enable")
        await call("Network.setCacheDisabled", cacheDisabled=True)
        for step in steps:
            if step[0] == "eval":
                r = await call("Runtime.evaluate", expression=step[1], awaitPromise=True, returnByValue=True)
                print("eval ->", json.dumps(r.get("result", {}).get("value", r))[:600])
            elif step[0] == "wait":
                await asyncio.sleep(step[1])
            elif step[0] == "size":
                await call("Emulation.setDeviceMetricsOverride", width=step[1], height=step[2], deviceScaleFactor=step[4] if len(step) > 4 else 1, mobile=bool(step[3]))
            elif step[0] == "nav":
                await call("Page.navigate", url=step[1])
            elif step[0] == "shot":
                r = await call("Page.captureScreenshot", format="png")
                open(step[1], "wb").write(base64.b64decode(r["data"]))
                print("shot", step[1])

asyncio.run(main())
