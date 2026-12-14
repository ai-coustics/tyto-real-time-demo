"""Deploy only staging with modal deploy -e tyto-demo deploy/modal_app.py."""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
NAME = "tyto-demo-stg"


def cache_models():
    from aic_sdk import Model

    cache = Path.home() / ".cache/pipecat/aic-models"
    cache.mkdir(parents=True, exist_ok=True)
    for model in ("tyto-1.2-l-16khz", "quail-vf-2.3-l-16khz", "vad-ms-2.1-xxs-16khz", "vad-vf-2.1-s-16khz"):
        Model.download(model, str(cache))


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "pipecat-ai[aic,deepgram,openai,runner,websocket]==1.16.0",
        "aic-sdk==3.4.0", "openai==2.54.0", "deepgram-sdk==7.16.0",
    )
    .run_function(cache_models)
    .env({"LOGURU_LEVEL": "WARNING", "STAGING_ORIGIN": f"https://ai-coustics-tyto-demo--{NAME}.modal.run"})
)

# Mount the runtime files explicitly. The checkout contains local credentials,
# recordings and a licensed font that must stay on the developer's machine.
for file in [
    ROOT / "bot.py", ROOT / "deploy/staging.py", *sorted((ROOT / "tyto_demo").glob("*.py")),
    *(ROOT / "web" / name for name in (
        "index.html", "app.js", "mic.js", "tokens.css", "components.css", "app.css",
        "fonts/DepartureMono-OFL.txt", "fonts/DepartureMono-Regular.woff2",
    )),
    *(ROOT / f"tools/clips/tv{i}.wav" for i in range(1, 4)),
]:
    image = image.add_local_file(file, remote_path=f"/root/{file.relative_to(ROOT)}")

app = modal.App(NAME)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name(
        "tyto-demo-keys", required_keys=["AIC_SDK_LICENSE", "OPENAI_API_KEY", "DEEPGRAM_API_KEY"]
    )],
    cpu=4, memory=4096, timeout=720, scaledown_window=600,
    # Keep browser history and the active sockets on the same ephemeral filesystem.
    max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.asgi_app(label=NAME)
def web():
    from deploy.staging import app as server
    return server
