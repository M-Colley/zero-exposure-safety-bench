"""Web server of the review interface.

The browser receives opaque trial tokens. Labels, conditions and correct decisions stay on the
server, and the original photo is sent only after a reveal was recorded.
"""

# FastAPI evaluates the annotations of nested functions, so they must not be postponed here.
import os
import smtplib
from collections.abc import Callable, Sequence
from email.message import EmailMessage
from importlib.resources import files
from typing import Annotated, Any

from fastapi import Cookie, Depends, FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.responses import FileResponse, JSONResponse, RedirectResponse

from zesb.review.engine import Engine
from zesb.review.store import IdentityStore
from zesb.schemas import SafeError

COOKIE = "zesb_login"
SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
        "font-src 'self' data:; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Robots-Tag": "noindex",
}
Mailer = Callable[[str, str], None]


class LoginRequest(BaseModel):
    """Address that should receive a login code."""

    email: str = Field(min_length=6, max_length=200)


class LoginCode(LoginRequest):
    """Address with the code that was sent to it."""

    code: str = Field(pattern=r"^\d{6}$")


class RevealRequest(BaseModel):
    """Request to see the original photo of a trial."""

    token: str = Field(max_length=64)
    time_ms: float


class AnswerRequest(RevealRequest):
    """Decision on a trial."""

    flagged: bool
    hidden_ms: float = 0.0


class StepRequest(BaseModel):
    """Completion of a screen, with its answers if it has any."""

    step: str = Field(max_length=32)
    answers: dict[str, str | int | float | None] = Field(default_factory=dict, max_length=60)


def normalise_email(email: str, domains: list[str], blocked: list[str]) -> str:
    """Lower-case address without tag; raises unless its domain is eligible."""
    local, _, domain = email.strip().lower().rpartition("@")
    local = local.split("+")[0]

    def inside(names: list[str]) -> bool:
        return any(domain == name or domain.endswith("." + name) for name in names)

    if not local or any(c.isspace() for c in local) or not inside(domains) or inside(blocked):
        raise SafeError(f"Please use an address that ends in {' or '.join(domains)}")
    return f"{local}@{domain}"


def smtp_mailer() -> Mailer:
    """Mailer configured by ZESB_SMTP_HOST, _PORT, _USER, _PASSWORD and ZESB_MAIL_FROM."""
    host, sender = os.environ.get("ZESB_SMTP_HOST"), os.environ.get("ZESB_MAIL_FROM")
    if not host or not sender:
        raise SafeError("Set ZESB_SMTP_HOST and ZESB_MAIL_FROM, or start with --print-codes")

    def send(email: str, code: str) -> None:
        message = EmailMessage()
        message["From"], message["To"] = sender, email
        message["Subject"] = "Your login code"
        message.set_content(f"Your code is {code}. It is valid for 20 minutes.")
        with smtplib.SMTP(host, int(os.environ.get("ZESB_SMTP_PORT", "587")), timeout=20) as smtp:
            smtp.starttls()
            if user := os.environ.get("ZESB_SMTP_USER"):
                smtp.login(user, os.environ["ZESB_SMTP_PASSWORD"])
            smtp.send_message(message)

    return send


def create_app(
    engine: Engine,
    identity: IdentityStore,
    mailer: Mailer,
    secure_cookie: bool = True,
    earlier: Sequence[IdentityStore] = (),
) -> FastAPI:
    """Application for one study instance. People from ``earlier`` instances cannot log in."""
    app = FastAPI(title="zesb review", docs_url=None, redoc_url=None, openapi_url=None)
    static = files("zesb.review") / "static"

    @app.middleware("http")
    async def protect(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    @app.exception_handler(SafeError)
    async def explain(_: Request, exc: SafeError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    def remember(response: Response, token: str) -> None:
        response.set_cookie(COOKIE, token, httponly=True, secure=secure_cookie, samesite="lax")

    def participant(zesb_login: Annotated[str | None, Cookie()] = None) -> str:
        code = identity.who(zesb_login)
        if code is None:
            raise HTTPException(401, "Please log in")
        return code

    Participant = Annotated[str, Depends(participant)]

    def consenting(code: Participant) -> str:
        if not identity.has_consented(code):
            raise HTTPException(403, "Consent is missing")
        return code

    Consenting = Annotated[str, Depends(consenting)]

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(static / "index.html"))

    @app.post("/api/login")
    def login(body: LoginRequest) -> dict[str, str]:
        email = normalise_email(
            body.email, engine.config.email_domains, engine.config.blocked_domains
        )
        if any(other.knows(email) for other in earlier):
            raise SafeError("You already took part in an earlier part of this study. Thank you.")
        code = identity.issue_code(email)
        if code is not None:
            mailer(email, code)
        return {"email": email}

    @app.post("/api/verify")
    def verify(body: LoginCode, response: Response) -> dict[str, bool]:
        email = normalise_email(
            body.email, engine.config.email_domains, engine.config.blocked_domains
        )
        token = identity.redeem(email, body.code)
        if token is None:
            raise HTTPException(400, "The code is wrong or no longer valid")
        remember(response, token)
        return {"ok": True}

    @app.get("/enter/{token}")
    def enter(token: str) -> RedirectResponse:
        """Personal invitation link; the token moves to a cookie and leaves the address bar."""
        if identity.who(token) is None:
            raise HTTPException(404, "This link is not valid")
        response = RedirectResponse("/", status_code=303)
        remember(response, token)
        return response

    @app.get("/api/screen")
    def screen(code: Participant) -> dict[str, Any]:
        return engine.screen(code)

    @app.post("/api/step")
    def step(body: StepRequest, code: Participant) -> dict[str, Any]:
        if body.step == "consent":
            if engine.screen(code)["step"] == "consent":  # not if the last place was just taken
                identity.consent(code, engine.config.version)
                engine.submit(code, body.step, {})
        elif not identity.has_consented(code):
            raise HTTPException(403, "Consent is missing")
        else:
            engine.submit(code, body.step, dict(body.answers))
        return engine.screen(code)

    @app.post("/api/reveal")
    def reveal(body: RevealRequest, code: Consenting) -> dict[str, bool]:
        engine.reveal(code, body.token, body.time_ms)
        return {"ok": True}

    @app.post("/api/answer")
    def answer(body: AnswerRequest, code: Consenting) -> dict[str, Any]:
        return engine.answer(code, body.token, body.flagged, body.time_ms, body.hidden_ms)

    @app.get("/api/photo/{token}")
    def photo(token: str, code: Consenting) -> Response:
        return Response(engine.photo(code, token, original=False), media_type="image/jpeg")

    @app.get("/api/original/{token}")
    def original(token: str, code: Consenting) -> Response:
        return Response(engine.photo(code, token, original=True), media_type="image/jpeg")

    @app.get("/api/example/{option}/{number}")
    def example(option: int, number: int, _: Consenting) -> Response:
        return Response(engine.example(option, number), media_type="image/jpeg")

    app.mount("/static", StaticFiles(directory=str(static)), name="static")
    return app
