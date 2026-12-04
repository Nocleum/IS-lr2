import argparse
from openai import OpenAI
from src.lr2.config import load_endpoint

if __name__ == "__main__":
    p=argparse.ArgumentParser(description="Check the OpenAI-compatible LR1 endpoint without running a scored LR2 call")
    p.add_argument("--endpoint",default="endpoint.yaml")
    a=p.parse_args()
    ep=load_endpoint(a.endpoint)
    client=OpenAI(base_url=ep["base_url"],api_key=ep.get("api_key","none"),timeout=30,max_retries=0)
    models=client.models.list()
    print("Endpoint OK:",ep["base_url"])
    print("Available model IDs:",[m.id for m in models.data])
    if ep["model"] not in [m.id for m in models.data]:
        print("WARNING: configured model ID is not in /v1/models; check endpoint.yaml model name")
    client.close()
