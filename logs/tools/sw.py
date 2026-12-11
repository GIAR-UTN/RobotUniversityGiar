import asyncio,json,websockets
async def main():
    async with websockets.connect("ws://localhost:9017/ws",max_size=None) as w:
        await w.send(json.dumps({"id":1,"method":"request_switch","params":{"name":"g1edu_antagonist_walk_far_v1"}}))
        while True:
            r=json.loads(await w.recv())
            if r.get("id")==1:
                print(r); break
asyncio.run(main())
