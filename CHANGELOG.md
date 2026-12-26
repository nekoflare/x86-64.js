# Changelog

## Unreleased

- `iretq`, with which Windows goes on after an exception.
- `lsl`, with which Windows finds out which CPU it's on: `limits` says what
  it gives.

## 0.2.1

- `mov` from a segment register, which Windows' exceptions need. What's in
  those is as on Linux, unless `selectors` says otherwise.

## 0.2.0

- `backend: "webassembly"` compiles what runs often to WebAssembly instead of
  JavaScript.
- `memory` may be a `WebAssembly.Memory`.
- `npm run bench` compares both with the CPU itself.

## 0.1.0

The first version.
