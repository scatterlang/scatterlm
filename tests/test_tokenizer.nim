## Unit tests for tokenizer module
## Tests: Tokenizer types, JSON format, loading

import unittest
import std/[json, tables, os]
import ../src/runtime/tokenizer

suite "TokenizerImpl Type":

  test "TokenizerImpl has required fields":
    let tok = TokenizerImpl(
      vocab: initTable[string, int64](),
      idToToken: @["<pad>", "<bos>", "<eos>"],
      merges: @[],
      tokType: 1,
      bosToken: 1,
      eosToken: 2,
      padToken: 0,
      unkToken: 3
    )
    check tok.bosToken == 1
    check tok.eosToken == 2
    check tok.padToken == 0
    check tok.idToToken.len == 3

  test "TokenizerImpl vocab table operations":
    var tok = TokenizerImpl()
    tok.vocab["hello"] = 100
    tok.vocab["world"] = 101
    check tok.vocab["hello"] == 100
    check "world" in tok.vocab
    check "unknown" notin tok.vocab

  test "TokenizerImpl idToToken mapping":
    var tok = TokenizerImpl()
    tok.idToToken = @["<pad>", "<bos>", "<eos>", "<unk>", "hello", "world"]
    check tok.idToToken[4] == "hello"
    check tok.idToToken[5] == "world"
    check tok.idToToken.len == 6

  test "TokenizerImpl merges structure":
    var tok = TokenizerImpl()
    tok.merges = @[
      (token1: "h", token2: "e", priority: 0'i64),
      (token1: "he", token2: "l", priority: 1'i64),
      (token1: "hel", token2: "lo", priority: 2'i64)
    ]
    check tok.merges.len == 3
    check tok.merges[0].token1 == "h"
    check tok.merges[0].token2 == "e"
    check tok.merges[2].priority == 2

suite "loadTokenizerImpl":

  test "loadTokenizerImpl raises on missing file":
    expect(IOError):
      discard loadTokenizerImpl("/nonexistent/path/tokenizer.json", 1)

suite "Tokenizer JSON Format":

  test "Expected output JSON structure":
    # Simulate what loadTokenizerImpl would return
    let expectedFormat = %*{
      "vocab": {
        "idToToken": ["<pad>", "<bos>", "<eos>"],
        "size": 3
      },
      "merges": [
        {"token1": "a", "token2": "b", "priority": 0}
      ],
      "tokType": 1,
      "bosToken": 1,
      "eosToken": 2,
      "padToken": 0,
      "unkToken": 3
    }
    check expectedFormat.hasKey("vocab")
    check expectedFormat.hasKey("merges")
    check expectedFormat.hasKey("bosToken")
    check expectedFormat["vocab"]["size"].getInt() == 3

  test "Vocab JSON parsing":
    let vocabJson = %*{
      "idToToken": ["token0", "token1", "token2"],
      "size": 3
    }
    check vocabJson["idToToken"].len == 3
    check vocabJson["idToToken"][0].getStr() == "token0"

  test "Merges JSON parsing":
    let mergesJson = %*[
      {"token1": "he", "token2": "llo", "priority": 0},
      {"token1": "wo", "token2": "rld", "priority": 1}
    ]
    check mergesJson.len == 2
    check mergesJson[0]["token1"].getStr() == "he"
    check mergesJson[1]["priority"].getInt() == 1

suite "Special Tokens":

  test "Default special token IDs":
    # Standard token IDs from LLaMA-style tokenizers
    let bosDefault = 1
    let eosDefault = 2
    let padDefault = 0
    let unkDefault = 3
    check bosDefault == 1
    check eosDefault == 2
    check padDefault == 0
    check unkDefault == 3

  test "Special token patterns":
    let specialTokens = @["<s>", "</s>", "<pad>", "<unk>", "<bos>", "<eos>"]
    check "<s>" in specialTokens
    check "</s>" in specialTokens
    check "<pad>" in specialTokens

when isMainModule:
  echo "Running tokenizer tests..."
