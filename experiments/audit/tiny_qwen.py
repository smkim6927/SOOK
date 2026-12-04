"""Save a random two-layer Qwen3 with a letter-only tokenizer, for pipeline checks without downloads."""
import sys
from pathlib import Path
from string import ascii_uppercase

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

out = Path(sys.argv[1])
tokens = ["<pad>", "<unk>", "<eos>", *ascii_uppercase]
raw = Tokenizer(WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="<unk>"))
raw.pre_tokenizer = Whitespace()
tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")
tok.chat_template = "{{ messages[0]['content'] }}\n"
tok.save_pretrained(out)
Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tokens), hidden_size=32, head_dim=8, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             pad_token_id=0, eos_token_id=2, bos_token_id=2)).save_pretrained(out)
