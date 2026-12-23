# Direct connectors

General AI chat models use LangChain. The live speech-to-speech route uses Pipecat's OpenAI Realtime connector because the LangChain integration lacks that interface. Model configuration and data policy still apply.

Datalab, Sarvam and GPT Live calls record content-free usage through the installation's meter and count against its monthly limit.

| Connector | Existing tool | Why it is direct | Data boundary and proof |
|---|---|---|---|
| Docling | Docling document conversion | Local text and location reader | Local assets, page and area proof |
| pdfplumber | pdfplumber PDF text and geometry | Local ruled-table reader for digital PDFs | No upload; page and row words, password supplied per read |
| Datalab Convert | Datalab document conversion | Structured reader for Shop Invoices | Authorize upload and every poll, verify original reader text and locations |
| Exotel | Pipecat Exotel serializer and WebSocket transport | Phone media stream | Authorize the accepted peer and outbound frames, verify call moments |
| Sarvam | Pipecat Sarvam speech services | Speech recognition and synthesis | Authorize every socket and message, verify call moments |
| Silero | Pipecat voice activity detection | Local detector for the step-mode call | Local frames, voice locations derived from the transcript |
| GPT Live | Pipecat OpenAI Realtime | Live speech-to-speech | Authorize every socket and message, verify call moments |

Install the `pdfplumber` extra to use `PdfplumberReader` from
`quest_framework.documents.pdfplumber_reader`. Configure the header words and
first-column row-start regular expression for the source layout, then call
`read(source, password=...)` when needed. The password is passed only to that
read. The reader returns page quotes, not parsed transaction values. It needs
a text layer and vertical column rules. The first and last columns can have
open sides when a horizontal rule beneath the headings marks the table width.
An image-only page raises `ReaderError("cannot read: scanned page")`. Missing
table headers or boundaries also raise `ReaderError` rather than inventing rows.
