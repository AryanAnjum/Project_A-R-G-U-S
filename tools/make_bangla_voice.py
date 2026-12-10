"""Make ARGUS's Bangla voice (models/voice/bn_male) from Coqui TTS's Bangla male VITS model.

You do not need this to run ARGUS: the ARGUS zip already has the finished folder. It is here so the voice
can be made again. It needs a separate Python environment (not ARGUS's venv):

    python -m venv voice_venv
    voice_venv\\Scripts\\pip install coqui-tts torch torchaudio torchcodec onnx
    voice_venv\\Scripts\\python tools\\make_bangla_voice.py

It downloads the model (about 900 MB, from Coqui's GitHub release), checks it, converts it to ONNX and writes:

    models/voice/bn_male/model.onnx    the voice (about 115 MB), run by onnxruntime on the processor
    models/voice/bn_male/tokens.txt    the letters it reads, one per line: "<letter> <id>"
    models/voice/bn_male/voice.json    sample rate and speaking settings
    models/voice/bn_male/README.txt    where it comes from and its licence

The voice: "tts_models/bn/custom/vits-male", a single-speaker Bangla male voice by Mobassir Hossen
(https://github.com/mobassir94/comprehensive-bangla-tts), released by Coqui TTS under Apache 2.0.
"""
import argparse
import json
import os
import shutil
import urllib.request
import zipfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
URL = "https://github.com/coqui-ai/TTS/releases/download/v0.13.3_models/tts_models--bn--custom--vits_male.zip"
SETTINGS = {
    "name": "ARGUS Bangla male (Coqui bn/custom/vits-male)",
    "model": "model.onnx",
    "sample_rate": 22050,
    "add_blank": True,
    # speaking settings: Coqui's own. Calmer settings (noise 0.5, 0.8) were not read more clearly by speech
    # recognition on ARGUS's guidance lines (median error 21.7 % against 20.8 %).
    "noise_scale": 0.667,
    "noise_scale_dp": 1.0,
    "length_scale": 1.0,
    "license": "Apache-2.0",
    "source": "https://github.com/mobassir94/comprehensive-bangla-tts (Coqui TTS tts_models/bn/custom/vits-male)",
}
README = """ARGUS Bangla voice (adult male)

Made with tools/make_bangla_voice.py from Coqui TTS's "tts_models/bn/custom/vits-male":
a single-speaker Bangla male VITS voice by Mobassir Hossen
(https://github.com/mobassir94/comprehensive-bangla-tts), released under the Apache License 2.0.
Converted to ONNX for ARGUS; the voice itself is unchanged.

ARGUS runs it with onnxruntime on the processor (no graphics memory), with or without internet.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "models", "voice", "bn_male"))
    ap.add_argument("--work", default=os.path.join(REPO_ROOT, "models", "voice", "_download"))
    args = ap.parse_args()

    import torch
    from TTS.tts.configs.vits_config import VitsConfig
    from TTS.tts.models.vits import Vits

    os.makedirs(args.work, exist_ok=True)
    zip_path = os.path.join(args.work, "vits_male.zip")
    if not os.path.isfile(zip_path):
        print(f"Downloading {URL} (about 900 MB)...")
        urllib.request.urlretrieve(URL, zip_path + ".part")
        os.replace(zip_path + ".part", zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(args.work)
    src = os.path.join(args.work, "tts_models--bn--custom--vits_male")

    cfg = VitsConfig()
    cfg.load_json(os.path.join(src, "config.json"))
    model = Vits.init_from_config(cfg)
    model.load_checkpoint(cfg, os.path.join(src, "model_file.pth"), eval=True)
    assert not model.tokenizer.use_eos_bos and model.tokenizer.add_blank
    test = "থামুন! সামনে সিঁড়ি।"
    ids = model.tokenizer.text_to_ids(test)
    with torch.no_grad():
        out = model.inference(torch.LongTensor([ids]), aux_input={"x_lengths": torch.LongTensor([len(ids)])})
    print(f"PyTorch check: {out['model_outputs'].shape[-1] / 22050:.2f} s of speech")

    os.makedirs(args.out, exist_ok=True)
    model.export_onnx(os.path.join(args.out, "model.onnx"), verbose=False)
    vocab = model.tokenizer.characters.vocab
    with open(os.path.join(args.out, "tokens.txt"), "w", encoding="utf-8") as f:
        for i, c in enumerate(vocab):
            f.write(f"{c} {i}\n")
    with open(os.path.join(args.out, "voice.json"), "w", encoding="utf-8") as f:
        json.dump(SETTINGS, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "README.txt"), "w", encoding="utf-8") as f:
        f.write(README)

    # The same ids as ARGUS's own reader (src/argus_tts.py), or the voice would read the wrong letters.
    index = {c: i for i, c in enumerate(vocab)}
    mine = [index[c] for c in test if c in index]
    blanked = [index["<BLNK>"]] * (2 * len(mine) + 1)
    blanked[1::2] = mine
    assert blanked == ids, "ARGUS's letter ids differ from Coqui's"
    shutil.rmtree(src, ignore_errors=True)
    print(f"Done: {args.out}")


if __name__ == "__main__":
    main()
