"""Host-pluggable message tokens; standalone RadForge stays translation-free."""
from functools import lru_cache
from importlib.resources import files  # retained for host catalog monkeypatching
import json
from string import Formatter

_LOCALES_PROVIDER = None
_BUILTIN_PROVIDER = None


def register_catalog_provider(locales_fn, builtin_fn):
    """Allow a host application (such as VoxPlane) to supply translation catalogs."""
    global _LOCALES_PROVIDER, _BUILTIN_PROVIDER
    _LOCALES_PROVIDER = locales_fn
    _BUILTIN_PROVIDER = builtin_fn
    bundled_locales.cache_clear()
    builtin.cache_clear()


@lru_cache(maxsize=1)
def bundled_locales():
    if _LOCALES_PROVIDER is not None:
        return tuple(_LOCALES_PROVIDER())
    return ()


@lru_cache(maxsize=16)
def builtin(locale='zh-CN'):
    if _BUILTIN_PROVIDER is not None:
        return _BUILTIN_PROVIDER(locale)
    return {'messages': {}}


def parameters(text):
    result = set()
    for _, field, spec, conversion in Formatter().parse(text):
        if field is not None:
            if not field.isidentifier() and not field.isdecimal() and field != '':
                raise ValueError('Invalid message parameter')
            if '{' in spec or conversion:
                raise ValueError('Invalid message format')
            result.add((field, spec))
    return result


def _standalone_text(key, args, values):
    if not args and not values:
        return key
    parts = [repr(v) for v in args] + [f"{k}={v!r}" for k, v in sorted(values.items())]
    return f"{key}({', '.join(parts)})"


class Message(str):
    """Machine-keyed message token; translated only when a host catalog is registered."""

    def __new__(cls, key, *args, **values):
        messages_map = builtin().get('messages', {})
        if key in messages_map:
            source = messages_map[key]
            try:
                canonical = source.format(*args, **values) if args or values else source
            except (KeyError, IndexError, ValueError):
                canonical = source
        else:
            canonical = _standalone_text(key, args, values)
        obj = super().__new__(cls, canonical)
        obj.key, obj.args, obj.values = key, args, values
        return obj

    def format(self, *args, **kwargs):
        return Message(self.key, *args, **kwargs)

    def __add__(self, other):
        return JoinedMessage((self, other))

    def __radd__(self, other):
        return JoinedMessage((other, self))

    def join(self, items):
        parts = []
        for index, item in enumerate(items):
            if index:
                parts.append(self)
            parts.append(item)
        return JoinedMessage(parts)

    def __reduce__(self):
        return (_restore, (self.key, self.args, self.values))


def _restore(key, args, values):
    return Message(key, *args, **values)


class JoinedMessage(str):
    def __new__(cls, parts):
        obj = super().__new__(cls, ''.join(str(p) for p in parts))
        obj.parts = tuple(parts)
        return obj

    def __add__(self, other):
        return JoinedMessage((self, other))

    def __radd__(self, other):
        return JoinedMessage((other, self))

    def __reduce__(self):
        return (JoinedMessage, (self.parts,))


message = Message
_active = None


def snapshot():
    return dict(_active.messages if _active is not None else builtin().get('messages', {}))


def localize(value, translations=None):
    if translations is None:
        translations = _active.messages if _active is not None else builtin().get('messages', {})
    if isinstance(value, BaseException):
        value = error_message(value)
    if isinstance(value, Message):
        fallback = builtin('en-US').get('messages', {}).get(value.key, str(value))
        template = translations.get(value.key, fallback)
        if value.args or value.values:
            try:
                return template.format(
                    *(localize(v, translations) for v in value.args),
                    **{k: localize(v, translations) for k, v in value.values.items()},
                )
            except (KeyError, IndexError, ValueError):
                return str(value)
        return template
    if isinstance(value, JoinedMessage):
        return ''.join(str(localize(v, translations)) for v in value.parts)
    if isinstance(value, dict):
        return {k: localize(v, translations) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [localize(v, translations) for v in value]
    return value


def error_message(error):
    if not isinstance(error, BaseException):
        return error
    if hasattr(error, 'code') and isinstance(getattr(error, 'code'), str):
        return Message(error.code, **getattr(error, 'params', {}))
    if isinstance(error, MemoryError):
        return Message('errors.outOfMemory')
    value = error.args[0] if len(error.args) == 1 and isinstance(error.args[0], (Message, JoinedMessage)) else str(error)
    return value or Message('errors.operationFailed')
