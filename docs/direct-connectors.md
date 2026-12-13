# Direct connectors

General AI chat models use LangChain. The live speech-to-speech route uses Pipecat's OpenAI Realtime connector because the LangChain integration lacks that interface. Model configuration and data policy still apply.

Datalab, Sarvam and GPT Live calls record content-free usage through the installation's meter and count against its monthly limit.

| Connector | Existing tool | Why it is direct | Data boundary and proof |
|---|---|---|---|
| Docling | Docling document conversion | Local text and location reader | Local assets, page and area proof |
| Datalab Convert | Datalab document conversion | Structured reader for RetailSync invoices | Authorize upload and every poll, verify original reader text and locations |
| Exotel | Pipecat Exotel serializer and WebSocket transport | Phone media stream | Authorize the accepted peer and outbound frames, verify call moments |
| Sarvam | Pipecat Sarvam speech services | Speech recognition and synthesis | Authorize every socket and message, verify call moments |
| Silero | Pipecat voice activity detection | Local detector for the step-mode call | Local frames, voice locations derived from the transcript |
| GPT Live | Pipecat OpenAI Realtime | Live speech-to-speech | Authorize every socket and message, verify call moments |
