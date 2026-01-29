## Scatter Runtime - Tokenizer Bridge
##
## Nim implementations for tokenizer functions

import std/[json, strutils, tables, os, parseutils]

type
  TokenizerImpl* = object
    vocab*: Table[string, int64]  # token -> id
    idToToken*: seq[string]       # id -> token
    merges*: seq[tuple[token1, token2: string, priority: int64]]
    tokType*: int64
    bosToken*: int64
    eosToken*: int64
    padToken*: int64
    unkToken*: int64

proc loadTokenizerImpl*(path: string, tokType: int64): JsonNode =
  ## Load tokenizer from HuggingFace format JSON
  ## Returns tokenizer data as JSON for Scatter to consume

  if not fileExists(path):
    raise newException(IOError, "Tokenizer file not found: " & path)

  let content = readFile(path)
  let data = parseJson(content)

  # Extract vocabulary
  var vocab = initTable[string, int64]()
  var idToToken: seq[string] = @[]

  if data.hasKey("model") and data["model"].hasKey("vocab"):
    let vocabJson = data["model"]["vocab"]
    for token, id in vocabJson:
      let tokenId = id.getInt()
      vocab[token] = tokenId

      # Build reverse mapping
      while idToToken.len <= tokenId:
        idToToken.add("")
      idToToken[tokenId] = token

  # Extract merges (BPE)
  var merges: seq[tuple[token1, token2: string, priority: int64]] = @[]
  if data.hasKey("model") and data["model"].hasKey("merges"):
    let mergesJson = data["model"]["merges"]
    var priority: int64 = 0
    for merge in mergesJson:
      let mergeStr = merge.getStr()
      let parts = mergeStr.split(" ")
      if parts.len == 2:
        merges.add((token1: parts[0], token2: parts[1], priority: priority))
        priority += 1

  # Extract special tokens
  var bosToken: int64 = 1
  var eosToken: int64 = 2
  var padToken: int64 = 0
  var unkToken: int64 = 3

  if data.hasKey("added_tokens"):
    for tokenInfo in data["added_tokens"]:
      if tokenInfo.hasKey("content") and tokenInfo.hasKey("id"):
        let content = tokenInfo["content"].getStr()
        let id = tokenInfo["id"].getInt()

        if content == "<s>" or content == "<bos>":
          bosToken = id
        elif content == "</s>" or content == "<eos>":
          eosToken = id
        elif content == "<pad>":
          padToken = id
        elif content == "<unk>":
          unkToken = id

  # Build result JSON
  var vocabArray = newJArray()
  for token in idToToken:
    vocabArray.add(newJString(token))

  var mergesArray = newJArray()
  for merge in merges:
    mergesArray.add(%* {
      "token1": merge.token1,
      "token2": merge.token2,
      "priority": merge.priority
    })

  result = %* {
    "vocab": {
      "idToToken": vocabArray,
      "size": idToToken.len
    },
    "merges": mergesArray,
    "tokType": tokType,
    "bosToken": bosToken,
    "eosToken": eosToken,
    "padToken": padToken,
    "unkToken": unkToken
  }

# Export for linking
{.push exportc, dynlib.}

proc scatterTokenizerLoad(pathPtr: cstring, pathLen: int, tokType: int64): cstring =
  ## C-compatible entry point for loading tokenizer
  let path = $pathPtr
  try:
    let tokenizer = loadTokenizerImpl(path, tokType)
    return cstring($tokenizer)
  except:
    return cstring("{\"error\": \"" & getCurrentExceptionMsg() & "\"}")

{.pop.}
