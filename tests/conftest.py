from io import BytesIO

import pytest
from docx import Document


def _save(document):
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _add_table(document, rows):
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    for row_cells, values in zip(table.rows, rows):
        for cell, value in zip(row_cells.cells, values):
            cell.text = value
    return table


@pytest.fixture
def make_docx():
    def build(paragraphs, tables=(), table_after=None):
        document = Document()
        for index, (style, text) in enumerate(paragraphs):
            document.add_paragraph(text, style=style)
            if index == table_after:
                for rows in tables:
                    _add_table(document, rows)
        if table_after is None:
            for rows in tables:
                _add_table(document, rows)
        return _save(document)

    return build


@pytest.fixture
def make_docx_bold():
    def build(text):
        document = Document()
        document.add_paragraph().add_run(text).bold = True
        return _save(document)

    return build


PAGE_HEIGHT = 792


@pytest.fixture
def make_pdf():
    """Page items: ("text", y, text, size, bold), ("bullet", y, text) or ("table", y, rows); y counts down from the top."""
    from reportlab.lib import colors
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Table

    def build(pages):
        buffer = BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=(612, PAGE_HEIGHT))
        for items in pages:
            for item in items:
                if item[0] == "text":
                    _, y, text, size, bold = item
                    pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
                    pdf.drawString(72, PAGE_HEIGHT - y, text)
                elif item[0] == "bullet":
                    _, y, text = item
                    pdf.setFont("ZapfDingbats", 11)
                    pdf.drawString(72, PAGE_HEIGHT - y, "l")
                    pdf.setFont("Helvetica", 11)
                    pdf.drawString(84, PAGE_HEIGHT - y, text)
                else:
                    _, y, rows = item
                    table = Table(rows, style=[("GRID", (0, 0), (-1, -1), 0.5, colors.black)])
                    _, height = table.wrapOn(pdf, 400, 400)
                    table.drawOn(pdf, 72, PAGE_HEIGHT - y - height)
            pdf.showPage()
        pdf.save()
        return buffer.getvalue()

    return build


@pytest.fixture(scope="session")
def model():
    from src.embedding_generator import load_model

    return load_model()


def _http_response(status):
    import httpx

    return httpx.Response(status, request=httpx.Request("POST", "https://example.test/v1/chat"))


@pytest.fixture
def api_errors():
    import openai

    response = _http_response
    return {
        "rate_limit": openai.RateLimitError("slow down", response=response(429), body=None),
        "timeout": openai.APITimeoutError(request=response(408).request),
        "connection": openai.APIConnectionError(request=response(503).request),
        "auth": openai.AuthenticationError("bad key", response=response(401), body=None),
    }


class FakeCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        from types import SimpleNamespace

        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        pieces = [None, *list(reply)] if reply else [None]
        return iter(
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))])
            for piece in pieces
        )


@pytest.fixture
def fake_client_factory():
    from types import SimpleNamespace

    def build(replies):
        completions = FakeCompletions(replies)
        return SimpleNamespace(chat=SimpleNamespace(completions=completions))

    return build
