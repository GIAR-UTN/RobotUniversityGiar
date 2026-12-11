import asyncio,json,websockets
async def main():
    async with websockets.connect("ws://localhost:9017/ws",max_size=None) as w:
        await w.send(json.dumps({"id":1,"method":"status","params":{}}))
        while True:
            r=json.loads(await w.recv())
            if r.get("id")==1:
                s=r["result"]; print({k:s.get(k) for k in("active","pending","policies","paused","walk_target")}); break
asyncio.run(main())
