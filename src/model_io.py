"""Memuat model.joblib yang dibuat di sistem operasi lain (Windows <-> Linux).

Pickle XGBoost menyimpan "snapshot" berisi Config dan Model. Di dalam Config ada
rng_state, status generator acak yang ditulis berbeda oleh Linux (angka desimal) dan
Windows (heksadesimal). XGBoost di Windows menolak snapshot dari Linux dengan error
"input stream corrupted", walau versinya sama dan pohonnya identik.

Bila itu terjadi, loader ini hanya mengambil bagian Model dari snapshot yang sama,
lalu memuatnya dengan Booster.load_model, format resmi XGBoost yang portabel. Config
(rng_state dan parameter training) tidak diperlukan untuk prediksi.
"""
from __future__ import annotations

import struct
from contextlib import contextmanager

import joblib

# panjang data per penanda tipe UBJSON (format snapshot XGBoost)
_NUM = {b"i": 1, b"U": 1, b"I": 2, b"l": 4, b"L": 8, b"d": 4, b"D": 8, b"C": 1}
_INT = {b"i": "b", b"U": "B", b"I": ">h", b"l": ">i", b"L": ">q"}


class _Reader:
    def __init__(self, buf: bytes):
        self.b, self.p = buf, 0

    def marker(self) -> bytes:
        m = self.b[self.p:self.p + 1]
        self.p += 1
        if not m:
            raise ValueError("data UBJSON terpotong")
        return m

    def length(self) -> int:
        m = self.marker()
        if m not in _INT:
            raise ValueError(f"penanda panjang tidak dikenal: {m!r}")
        n = _NUM[m]
        v = struct.unpack(_INT[m], self.b[self.p:self.p + n])[0]
        self.p += n
        return v

    def key(self) -> str:
        n = self.length()
        k = self.b[self.p:self.p + n].decode()
        self.p += n
        return k

    def skip(self, m: bytes | None = None) -> None:
        m = m or self.marker()
        if m in _NUM:
            self.p += _NUM[m]
        elif m in (b"S", b"H"):
            n = self.length()  # baca dulu: length() ikut menggeser self.p
            self.p += n
        elif m in (b"T", b"F", b"Z", b"N"):
            pass
        elif m in (b"[", b"{"):
            self._container(close=b"]" if m == b"[" else b"}", keyed=m == b"{")
        else:
            raise ValueError(f"penanda UBJSON tidak dikenal: {m!r}")

    def _container(self, close: bytes, keyed: bool) -> None:
        typ = count = None
        if self.b[self.p:self.p + 1] == b"$":
            self.p += 1
            typ = self.marker()
        if self.b[self.p:self.p + 1] == b"#":
            self.p += 1
            count = self.length()
        if count is None:
            while self.b[self.p:self.p + 1] != close:
                if keyed:
                    self.key()
                self.skip()
            self.p += 1
            return
        for _ in range(count):
            if keyed:
                self.key()
            self.skip(typ)


def snapshot_model_part(snapshot: bytes) -> bytes:
    """Ambil byte objek "Model" dari snapshot XGBoost {"Config": ..., "Model": ...}."""
    r = _Reader(snapshot)
    if r.marker() != b"{":
        raise ValueError("snapshot XGBoost bukan objek UBJSON")
    while r.b[r.p:r.p + 1] != b"}":
        name = r.key()
        start = r.p
        r.skip()
        if name == "Model":
            return snapshot[start:r.p]
    raise ValueError('snapshot XGBoost tidak punya bagian "Model"')


@contextmanager
def _portable_xgboost():
    """Selama blok ini, Booster yang gagal di-unpickle dimuat ulang dari bagian Model-nya."""
    from xgboost.core import Booster, XGBoostError

    original = Booster.__setstate__

    def setstate(self, state):
        try:
            original(self, dict(state))
            return
        except XGBoostError:
            raw = state.get("handle")
            if raw is None:
                raise
        tmp = Booster()
        tmp.load_model(bytearray(snapshot_model_part(bytes(raw))))
        handle, tmp.handle = tmp.handle, None  # pindahkan handle agar tidak dibebaskan oleh tmp
        self.__dict__.update({**state, "handle": handle})

    Booster.__setstate__ = setstate
    try:
        yield
    finally:
        Booster.__setstate__ = original


def load_model_artifact(path):
    """joblib.load yang tetap bisa membaca model XGBoost dari sistem operasi lain."""
    try:
        return joblib.load(path)
    except Exception as e:
        if type(e).__name__ != "XGBoostError":
            raise
    with _portable_xgboost():
        return joblib.load(path)
