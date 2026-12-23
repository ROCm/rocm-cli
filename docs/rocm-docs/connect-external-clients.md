<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Connect an external client

`rocm serve` publishes two HTTP endpoints for the model it serves: an
OpenAI-compatible one and an Anthropic-compatible one. A chat client, an editor
extension, or your own script can send requests to either instead of to a cloud
provider.

This page says where to find the two endpoints, which shape of base URL each
expects, what the Anthropic endpoint translates today, and what it refuses. It
does not list applications: whether any particular one works depends on the
requests it sends, and the sections below describe those. ROCm CLI is a Tech
Preview, and what these endpoints accept might change.

## Find the endpoints

`rocm services list` prints both for every local server, as two rows:

```
  endpoint: http://127.0.0.1:11435/v1
  anthropic endpoint: http://127.0.0.1:37295
```

- `endpoint:` is the OpenAI-compatible base URL. It ends in `/v1`.
- `anthropic endpoint:` is the Anthropic-compatible base URL. It does **not**
  end in `/v1`. The routes it answers already start with `/v1`, so a base URL
  with `/v1` added to it makes every request 404.

The ports differ from run to run, so read them from `rocm services list` rather
than copying the ones above. The `anthropic endpoint:` row appears once the
engine lists its model, so a server that has just started might not show it yet,
and a ready server whose endpoint does not answer is marked `(not responding)`.
See [Model serving](commands.md#model-serving).

## Point a client at an endpoint

Most clients take a base URL and a key, either as settings or as environment
variables, and expect the base URL in the shape their own vendor uses. Match the
shape to the endpoint:

| Client family | Base URL | Key |
|---|---|---|
| OpenAI-compatible, configured with `OPENAI_BASE_URL` and `OPENAI_API_KEY` or the equivalent settings | the `endpoint:` URL, ending in `/v1` | sent as `Authorization: Bearer <key>` |
| Anthropic-compatible, configured with `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY` or the equivalent settings | the `anthropic endpoint:` URL, with no `/v1` | sent as `x-api-key: <key>`, and `Authorization: Bearer <key>` is accepted too |

The Anthropic endpoint takes the key either way, so a client that sends
`x-api-key` by default needs no change. `rocm serve --require-api-key` prints
the key once and names only the bearer form, but both work. A request that
carries no key, or the wrong one, is answered with `401` and an Anthropic-format
`authentication_error`. For when a server requires a key at all, see
[Model serving](commands.md#model-serving).

```{note}
`OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` are also read by `rocm chat`, where
they mean something different: there they set the endpoint `rocm chat` sends its
own requests to, for its `openai` and `anthropic` providers. Exporting either
one to configure an external client changes `rocm chat` as well. See
[Environment variables](environment-variables.md#chat-and-dashboard).
```

## What the Anthropic endpoint translates

`rocm` runs a translation front on its own port, inside the serving process, so
it starts and stops with the server. Whatever model name a client sends, the
served model answers, and the reply names it.

These work:

- `POST /v1/messages` without streaming, answered with an Anthropic `Message`.
- Tools, without streaming: `tools` in the request, `tool_use` content blocks
  and `"stop_reason": "tool_use"` in the reply, and sending the result back as a
  `tool_result` block on the next turn. Only `custom` function tools.
- Streaming text, with no `tools`: `message_start`, `content_block_start`,
  `content_block_delta`, `content_block_stop`, `message_delta` carrying usage
  counts, then `message_stop`.
- Multi-turn conversations.
- A system prompt, sent as the top-level `system` field.
- `GET /v1/models`.

The official `anthropic` Python SDK drives all of them.

### What it refuses

Each of these is answered with `400` and an Anthropic-format
`invalid_request_error`, rather than being quietly ignored:

| Request | Reason |
|---|---|
| `stream: true` together with `tools` | Streamed tool calls are not translated. Send the request without `stream`. |
| Extended thinking (`thinking`) | Not translated. |
| Server tools, such as web search | Only `custom` function tools are accepted. |
| Image or other non-text content blocks in `messages` | Text only. |
| A `{"role": "system"}` message inside `messages` | Only `user` and `assistant` are accepted there. Send the system prompt as the top-level `system` field instead. |

### What is not there

- `POST /v1/messages/count_tokens` answers `404` with an empty body. A client
  that counts tokens before each request cannot do it here.
- `GET /v1/models` answers, but with an OpenAI-shaped listing passed straight
  through from the engine, not Anthropic model objects. The entries have no
  `type` and no `display_name`, so a client that parses the Anthropic shape
  will not read it.
- `GET /v1/models/{id}` is not a route.
- `404` and `405` replies have empty bodies. Only `400` and `401` carry
  Anthropic-format error JSON, so a client that reports the body of every
  failure shows nothing at all for a wrong path or method.

## What does not work yet

**Claude Code cannot use this endpoint.** Pointing it at the `anthropic
endpoint:` URL does not work, and no combination of its settings gets it
through. This was checked against Claude Code 2.1.353 by recording the requests
it sent. It is refused three times over:

1. It asks for extended thinking. Setting `MAX_THINKING_TOKENS=0` gets past this
   one.
2. It puts a `{"role": "system"}` message inside `messages`. Nothing turns that
   off.
3. It sends `stream: true` together with its full tool set. It always streams
   and always sends tools, and the shipped build has no setting that turns
   streaming off.

The last two have no way around them, so the endpoint cannot serve it today. A
client that can be told not to stream, or that sends no tools, is not affected
by the third point.

## Example: a tool-using exchange without streaming

Non-streaming requests, with or without tools, are what the endpoint translates
most completely, so an agent loop built on them runs against a served model
unchanged.

One request with `curl`, to check the endpoint answers. Both examples below
read the endpoint key from `ROCM_SERVE_API_KEY`, the variable `rocm serve`
itself reads, so the key stays out of your shell history and the process table:

```
export ROCM_SERVE_API_KEY=the-key-the-server-requires

curl -sS http://127.0.0.1:37295/v1/messages \
  -H 'content-type: application/json' \
  -H "x-api-key: $ROCM_SERVE_API_KEY" \
  -d '{
        "model": "local",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "Hello"}]
      }'
```

The same endpoint with the `anthropic` Python SDK, running a tool call to
completion: the model asks for the tool, your code runs it and sends the result
back as a `tool_result` block, and the model answers.

```python
import os

import anthropic

client = anthropic.Anthropic(
    base_url="http://127.0.0.1:37295",  # from `rocm services list`, no /v1
    api_key=os.environ["ROCM_SERVE_API_KEY"],
)

tools = [
    {
        "name": "gpu_count",
        "description": "Return the number of GPUs on this machine.",
        "input_schema": {"type": "object", "properties": {}},
    }
]


def run_tool(name, args):
    """Stand-in for the real work. Return a string the model can read."""
    return "1"


messages = [{"role": "user", "content": "How many GPUs are on this machine?"}]

reply = client.messages.create(
    model="local",  # any name: the served model answers
    max_tokens=512,
    system="Answer in one short sentence. Use a tool when one fits.",
    tools=tools,
    messages=messages,
)

while reply.stop_reason == "tool_use":
    messages.append({"role": "assistant", "content": reply.content})
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": run_tool(block.name, block.input),
                }
                for block in reply.content
                if block.type == "tool_use"
            ],
        }
    )
    reply = client.messages.create(
        model="local",
        max_tokens=512,
        system="Answer in one short sentence. Use a tool when one fits.",
        tools=tools,
        messages=messages,
    )

print("".join(block.text for block in reply.content if block.type == "text"))
```

Adding `stream=True` to either `messages.create` call makes the request a
streaming request with `tools`, which is refused. Drop `tools` to stream.

## Reaching an endpoint from another machine

Both endpoints bind the loopback interface by default, so only a client on the
same machine can reach them. Making one reachable from elsewhere takes more than
the default launch, and this page does not cover it. For the binding and
API-key options, see [Model serving](commands.md#model-serving).
