#!/usr/bin/env python3
"""Embed the chat template into tokenizer_config.json.

The training-suite v2.2.0 transformers build does not pick up a standalone
chat_template.json, and the current ModelScope snapshot keeps the template only
in that file. Both the Swift jinja template used for training and
prepare_qwen_data.py call tokenizer.apply_chat_template, which raises when
tokenizer.chat_template is unset. The original package ran an
ensure_chat_template.py step for the same reason; this is its equivalent.
"""

import json
import sys
from pathlib import Path


def main(model_dir):
    model = Path(model_dir)
    tokenizer_config_path = model / "tokenizer_config.json"
    tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    if tokenizer_config.get("chat_template"):
        print("chat_template already embedded in tokenizer_config.json")
        return 0
    template_file = model / "chat_template.json"
    if template_file.exists():
        template = json.loads(template_file.read_text(encoding="utf-8"))["chat_template"]
    else:
        template = (model / "chat_template.jinja").read_text(encoding="utf-8")
    tokenizer_config["chat_template"] = template
    tokenizer_config_path.write_text(json.dumps(tokenizer_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"embedded chat template ({len(template)} chars) into {tokenizer_config_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
