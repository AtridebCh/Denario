from langchain_anthropic import ChatAnthropic as _ChatAnthropic


def _text_only(content):
    if isinstance(content, str):
        return content
    return "".join(
        b if isinstance(b, str) else b.get("text", "")
        for b in content
        if isinstance(b, str) or b.get("type") == "text"
    )


class ChatAnthropic(_ChatAnthropic):
    def _stream(self, *args, **kwargs):
        for chunk in super()._stream(*args, **kwargs):
            chunk.message.content = _text_only(chunk.message.content)
            yield chunk
