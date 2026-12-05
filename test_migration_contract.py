#!/usr/bin/env python
"""Migration-contract integration tests for PyOTP provisioning URIs.

These tests treat ``provisioning_uri()`` -> ``parse_uri()`` as a single
migration operation: a credential that exists in one authenticator must be
reconstructable in another such that both

1. the account identity the user sees (issuer and account name), and
2. the verification parameters that actually decide whether a code is
   accepted (secret, algorithm, digits, period/counter, encoder),

survive the migration unchanged. A URI that merely parses is not sufficient.

Expectations follow the Google Authenticator Key URI Format
(https://github.com/google/google-authenticator/wiki/Key-Uri-Format) and
PyOTP's public parameter semantics (TOTP: ``interval``/time progress;
HOTP: ``initial_count``/counter progress; ``digits`` 6-8 for standard
encoders; ``algorithm`` SHA1/SHA256/SHA512; ``encoder=steam`` selects
``pyotp.contrib.Steam``).

Determinism: fixed secrets, fixed timestamps, and fixed counters only. No
test depends on the wall clock or on the process timezone.

The tests are written against the contract, not against the current
implementation. Where the current implementation deviates, the test is left
red on purpose so the deviation stays visible.
"""

import base64
import hashlib
import os
import sys
import unittest
import warnings
from typing import Any, ClassVar
from urllib.parse import parse_qsl, quote, urlparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import pyotp

# RFC 4226 / RFC 6238 test seed (20 bytes = 160 bits).
RFC_SECRET = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"
# 32-byte and 64-byte RFC 6238 seeds, used to exercise SHA256 / SHA512.
SHA256_SECRET = base64.b32encode(b"12345678901234567890123456789012").decode("ascii")
SHA512_SECRET = base64.b32encode(b"1234567890123456789012345678901234567890123456789012345678901234").decode("ascii")

# Fixed instants, all far from the wall clock and from DST boundaries.
T0 = 1111111109  # 2005-03-18T01:58:29Z, RFC 6238 step 37037036
T1 = 1234567890  # 2009-02-13T23:31:30Z
T2 = 2000000000  # 2033-05-18T03:33:20Z


def parse(uri: str) -> pyotp.OTP:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pyotp.InsecureSecretWarning)
        return pyotp.parse_uri(uri)


def query(url: str) -> dict[str, list[str]]:
    """All query values per key, preserving duplicates."""
    pairs = parse_qsl(urlparse(url).query, keep_blank_values=True)
    result: dict[str, list[str]] = {}
    for key, value in pairs:
        result.setdefault(key, []).append(value)
    return result


def label(url: str) -> tuple[str | None, str]:
    """Split the raw (still percent-encoded) path label into issuer and account."""
    path = urlparse(url).path[1:]
    parts = path.split(":", 1)
    if len(parts) == 1:
        return None, parts[0]
    return parts[0], parts[1]


def hmac_code(secret: str, digest: Any, digits: int, counter: int) -> str:
    """Independent HOTP reference implementation (RFC 4226), used as oracle."""
    import hmac
    import struct

    pad = len(secret) % 8
    if pad:
        secret += "=" * (8 - pad)
    key = base64.b32decode(secret, casefold=True)
    mac = hmac.new(key, struct.pack(">Q", counter), digest).digest()
    offset = mac[-1] & 0x0F
    value = struct.unpack(">I", mac[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(value % 10**digits).zfill(digits)


def totp_reference(secret: str, digest: Any, digits: int, timestamp: int, period: int) -> str:
    return hmac_code(secret, digest, digits, timestamp // period)


def raw_uri(raw_label: str, raw_query: str, kind: str = "totp") -> str:
    """Assemble a URI from components given already percent-encoded."""
    return f"otpauth://{kind}/{raw_label}?secret={RFC_SECRET}&{raw_query}"


class MigrationCredential:
    """A credential as configured in the source authenticator."""

    def __init__(
        self,
        secret: str,
        *,
        name: str,
        issuer: str | None,
        type: str = "totp",
        digits: int = 6,
        digest: Any = hashlib.sha1,
        interval: int = 30,
        initial_count: int = 0,
    ) -> None:
        self.secret = secret
        self.name = name
        self.issuer = issuer
        self.type = type
        self.digits = digits
        self.digest = digest
        self.interval = interval
        self.initial_count = initial_count

    @property
    def algorithm(self) -> str:
        return self.digest().name.upper()

    def build(self) -> pyotp.OTP:
        if self.type == "totp":
            return pyotp.TOTP(
                self.secret,
                digits=self.digits,
                digest=self.digest,
                name=self.name,
                issuer=self.issuer,
                interval=self.interval,
            )
        return pyotp.HOTP(
            self.secret,
            digits=self.digits,
            digest=self.digest,
            name=self.name,
            issuer=self.issuer,
            initial_count=self.initial_count,
        )

    def expected_codes(self) -> list[tuple[Any, str]]:
        """(callable-input, expected code) pairs computed independently of the URI."""
        if self.type == "totp":
            return [(t, totp_reference(self.secret, self.digest, self.digits, t, self.interval)) for t in (T0, T1, T2)]
        return [(n, hmac_code(self.secret, self.digest, self.digits, self.initial_count + n)) for n in (0, 1, 2)]


class MigrationContractMixin(unittest.TestCase):
    """Shared assertion helpers: the two guarantees a migration must keep."""

    def assert_identity_preserved(self, source: MigrationCredential, uri: str, migrated: pyotp.OTP) -> None:
        raw_issuer, raw_account = label(uri)
        self.assertEqual(migrated.name, source.name, "account name shown to the user changed during migration")
        self.assertEqual(migrated.issuer, source.issuer, "issuer shown to the user changed during migration")

        # The parameters must carry the same identity too, not just the object.
        q = query(uri)
        if source.issuer is None:
            self.assertIsNone(raw_issuer, "URI label unexpectedly carries an issuer prefix")
            self.assertNotIn("issuer", q)
        else:
            self.assertEqual(_unquote(raw_issuer), source.issuer, "URI label issuer differs from the credential")
            self.assertEqual(q.get("issuer"), [source.issuer], "issuer query parameter differs from the credential")
        self.assertEqual(_unquote(raw_account), source.name, "URI label account differs from the credential")

    def assert_parameters_preserved(self, source: MigrationCredential, migrated: pyotp.OTP) -> None:
        self.assertEqual(migrated.secret, source.secret, "secret changed during migration")
        self.assertEqual(migrated.digits, source.digits, "digits changed during migration")
        self.assertEqual(migrated.digest().name, source.algorithm.lower(), "algorithm changed during migration")
        if source.type == "totp":
            self.assertIsInstance(migrated, pyotp.TOTP)
            self.assertEqual(migrated.interval, source.interval, "TOTP period changed during migration")
        else:
            self.assertIsInstance(migrated, pyotp.HOTP)
            self.assertEqual(migrated.initial_count, source.initial_count, "HOTP counter changed during migration")

    def assert_codes_match(self, source: MigrationCredential, migrated: pyotp.OTP) -> None:
        for argument, expected in source.expected_codes():
            actual = migrated.at(argument)
            if source.type == "totp":
                context = f"TOTP code at {argument}"
            else:
                context = f"HOTP code at counter {source.initial_count + argument}"
            self.assertEqual(actual, expected, f"{context} does not match the source credential")
            self.assertEqual(len(actual), source.digits, "generated code length differs from configured digits")


def _unquote(text: str | None) -> str | None:
    from urllib.parse import unquote

    return None if text is None else unquote(text)


class TotpMigrationContract(MigrationContractMixin):
    """TOTP: algorithm, digits, period and the resulting time-based codes migrate."""

    CASES: ClassVar[list[MigrationCredential]] = [
        MigrationCredential(RFC_SECRET, name="alice@example.com", issuer="Secure App"),
        MigrationCredential(RFC_SECRET, name="alice@example.com", issuer=None, digits=8),
        MigrationCredential(RFC_SECRET, name="bob", issuer="Corp", digits=7, interval=60),
        MigrationCredential(SHA256_SECRET, name="carol", issuer="Corp", digest=hashlib.sha256, digits=8),
        MigrationCredential(SHA512_SECRET, name="dave", issuer="Corp", digest=hashlib.sha512, digits=8, interval=120),
    ]

    def test_round_trip_preserves_identity_parameters_and_codes(self):
        for source in self.CASES:
            with self.subTest(issuer=source.issuer, digits=source.digits, algorithm=source.algorithm):
                uri = source.build().provisioning_uri()
                migrated = parse(uri)
                self.assert_identity_preserved(source, uri, migrated)
                self.assert_parameters_preserved(source, migrated)
                self.assert_codes_match(source, migrated)

    def test_provisioning_uri_is_a_valid_key_uri(self):
        source = MigrationCredential(RFC_SECRET, name="alice@example.com", issuer="Secure App")
        uri = source.build().provisioning_uri()
        parsed = urlparse(uri)
        self.assertEqual(parsed.scheme, "otpauth")
        self.assertEqual(parsed.netloc, "totp")
        raw_issuer, raw_account = label(uri)
        self.assertEqual(_unquote(raw_issuer), "Secure App")
        self.assertEqual(_unquote(raw_account), "alice@example.com")
        q = query(uri)
        self.assertEqual(q["secret"], [RFC_SECRET])
        self.assertEqual(q["issuer"], ["Secure App"])
        # Defaults are omitted by the Key URI format; absent means the default.
        self.assertNotIn("algorithm", q)
        self.assertNotIn("digits", q)
        self.assertNotIn("period", q)

    def test_reconstructed_uri_and_codes_are_stable(self):
        # A migrated credential can be re-exported (another hop) without drift.
        source = MigrationCredential(SHA256_SECRET, name="carol", issuer="Corp", digest=hashlib.sha256, digits=8)
        uri = source.build().provisioning_uri()
        first = parse(uri)
        second = parse(first.provisioning_uri())
        self.assertEqual(first.provisioning_uri(), second.provisioning_uri())
        self.assertEqual(first.at(T0), second.at(T0))
        self.assertEqual(first.at(T2), second.at(T2))

    def test_period_changes_the_codes_it_must(self):
        # period is a verification parameter, not cosmetic: 60s ticks differ from 30s ticks.
        source = MigrationCredential(RFC_SECRET, name="bob", issuer="Corp", interval=60)
        uri = source.build().provisioning_uri()
        self.assertEqual(query(uri)["period"], ["60"])
        migrated = parse(uri)
        self.assertEqual(migrated.interval, 60)
        self.assertEqual(migrated.at(T0), totp_reference(RFC_SECRET, hashlib.sha1, 6, T0, 60))
        self.assertNotEqual(migrated.at(T0), totp_reference(RFC_SECRET, hashlib.sha1, 6, T0, 30))
        self.assertEqual(migrated.timecode(T1), T1 // 60)

    def test_algorithm_and_digits_survive_and_decide_codes(self):
        for digest, secret, digits, expected_params in (
            (hashlib.sha1, RFC_SECRET, 8, {}),
            (hashlib.sha256, SHA256_SECRET, 8, {"algorithm": "SHA256", "digits": "8"}),
            (hashlib.sha512, SHA512_SECRET, 8, {"algorithm": "SHA512", "digits": "8"}),
        ):
            with self.subTest(algorithm=digest().name):
                source = MigrationCredential(secret, name="u", issuer="Corp", digest=digest, digits=digits)
                uri = source.build().provisioning_uri()
                params = query(uri)
                for key, value in expected_params.items():
                    self.assertEqual(params.get(key), [value], f"URI does not advertise {key}")
                migrated = parse(uri)
                self.assert_parameters_preserved(source, migrated)
                self.assert_codes_match(source, migrated)

    def test_verification_accepts_the_migrated_credential_and_rejects_others(self):
        source = MigrationCredential(RFC_SECRET, name="alice", issuer="Corp", digits=8, digest=hashlib.sha256)
        migrated = parse(source.build().provisioning_uri())
        good = totp_reference(RFC_SECRET, hashlib.sha256, 8, T0, 30)
        self.assertTrue(migrated.verify(good, for_time=T0))
        self.assertFalse(migrated.verify(good, for_time=T0 + 30, valid_window=0))
        self.assertEqual(migrated.verify_and_get_timecode(good, for_time=T0), T0 // 30)
        # A wrong-algorithm code must not be accepted by the migrated credential.
        other = totp_reference(RFC_SECRET, hashlib.sha1, 8, T0, 30)
        self.assertNotEqual(good, other)
        self.assertFalse(migrated.verify(other, for_time=T0))

    def test_verification_is_independent_of_wall_clock(self):
        source = MigrationCredential(RFC_SECRET, name="alice", issuer="Corp")
        migrated = parse(source.build().provisioning_uri())
        self.assertTrue(migrated.verify(migrated.at(T1), for_time=T1))
        self.assertTrue(migrated.verify(migrated.at(T1), for_time=T1 + 1))  # same 30s window
        self.assertFalse(migrated.verify(migrated.at(T1), for_time=T1 + 30))  # next window
        self.assertTrue(migrated.verify(migrated.at(T1), for_time=T1 + 30, valid_window=1))


class HotpMigrationContract(MigrationContractMixin):
    """HOTP: algorithm, digits and counter progress migrate."""

    CASES: ClassVar[list[MigrationCredential]] = [
        MigrationCredential(RFC_SECRET, name="alice@example.com", issuer="Secure App", type="hotp"),
        MigrationCredential(RFC_SECRET, name="alice@example.com", issuer=None, type="hotp", initial_count=0),
        MigrationCredential(RFC_SECRET, name="bob", issuer="Corp", type="hotp", digits=8, initial_count=7),
        MigrationCredential(
            SHA256_SECRET, name="carol", issuer="Corp", type="hotp", digest=hashlib.sha256, digits=8, initial_count=42
        ),
        MigrationCredential(SHA512_SECRET, name="dave", issuer="Corp", type="hotp", digest=hashlib.sha512, digits=8),
    ]

    def test_round_trip_preserves_identity_parameters_and_codes(self):
        for source in self.CASES:
            with self.subTest(issuer=source.issuer, digits=source.digits, count=source.initial_count):
                uri = source.build().provisioning_uri()
                migrated = parse(uri)
                self.assert_identity_preserved(source, uri, migrated)
                self.assert_parameters_preserved(source, migrated)
                self.assert_codes_match(source, migrated)

    def test_counter_is_advertised_and_drives_progress(self):
        source = MigrationCredential(RFC_SECRET, name="bob", issuer="Corp", type="hotp", initial_count=7)
        uri = source.build().provisioning_uri()
        self.assertEqual(urlparse(uri).netloc, "hotp")
        self.assertEqual(query(uri)["counter"], ["7"])
        migrated = parse(uri)
        self.assertEqual(migrated.initial_count, 7)
        # Progress semantics: at(0) is the first unconsumed counter after migration.
        self.assertEqual(migrated.at(0), hmac_code(RFC_SECRET, hashlib.sha1, 6, 7))
        self.assertEqual(migrated.at(1), hmac_code(RFC_SECRET, hashlib.sha1, 6, 8))
        self.assertTrue(migrated.verify(migrated.at(0), counter=0))
        self.assertFalse(migrated.verify(migrated.at(0), counter=1))

    def test_zero_initial_count_is_migrated_not_dropped(self):
        # initial_count=0 is the HTML-form-falsy trap: it must still say hotp/counter=0.
        source = MigrationCredential(RFC_SECRET, name="alice", issuer="Corp", type="hotp", initial_count=0)
        uri = source.build().provisioning_uri()
        self.assertEqual(urlparse(uri).netloc, "hotp")
        self.assertEqual(query(uri)["counter"], ["0"])
        migrated = parse(uri)
        self.assertIsInstance(migrated, pyotp.HOTP)
        self.assertEqual(migrated.at(0), "755224")
        self.assertEqual(migrated.at(9), "520489")

    def test_algorithm_and_digits_survive_and_decide_codes(self):
        for digest, secret, digits, expected_params in (
            (hashlib.sha1, RFC_SECRET, 8, {"digits": "8"}),
            (hashlib.sha256, SHA256_SECRET, 8, {"algorithm": "SHA256", "digits": "8"}),
            (hashlib.sha512, SHA512_SECRET, 8, {"algorithm": "SHA512", "digits": "8"}),
        ):
            with self.subTest(algorithm=digest().name):
                source = MigrationCredential(secret, name="u", issuer="Corp", type="hotp", digest=digest, digits=digits)
                uri = source.build().provisioning_uri()
                params = query(uri)
                for key, value in expected_params.items():
                    self.assertEqual(params.get(key), [value], f"URI does not advertise {key}")
                migrated = parse(uri)
                self.assert_parameters_preserved(source, migrated)
                self.assert_codes_match(source, migrated)

    def test_reconstructed_uri_and_codes_are_stable(self):
        source = MigrationCredential(
            SHA256_SECRET, name="carol", issuer="Corp", type="hotp", digest=hashlib.sha256, digits=8, initial_count=42
        )
        uri = source.build().provisioning_uri()
        first = parse(uri)
        second = parse(first.provisioning_uri())
        self.assertEqual(first.provisioning_uri(), second.provisioning_uri())
        self.assertEqual(first.at(0), second.at(0))
        self.assertEqual(first.at(2), second.at(2))


class LabelEncodingMigrationContract(MigrationContractMixin):
    """Characters in the label must not cross into the parameter structure.

    The label is ``issuer:account`` where ``:`` is the only separator and every
    other reserved character is percent-encoded. A character that decodes back
    into ``?``, ``&``, ``=``, ``#`` or a raw ``:`` must remain part of the
    issuer/account text and must never be re-read as a query parameter or as an
    additional label separator.
    """

    NAMES: ClassVar[list[str]] = [
        "alice?digits=8",  # would hijack digits if unquoted early
        "alice&digits=8",  # would inject a second parameter
        "alice=admin",  # '=' inside the label
        "alice#fragment",  # '#' starts a URI fragment if unencoded
        "alice%20%26%20bob",  # pre-encoded-looking text stays literal
        "iván@example.com",  # non-ASCII
        "alice:admin",  # an account name containing the separator
    ]
    ISSUERS: ClassVar[list[str]] = [
        "Co?rp",
        "Co&rp",
        "Co=rp",
        "Co#rp",
        "Co%rp",
        "Co:rp",
        "Tek Çözüm",
    ]

    def _assert_clean_parameter_structure(self, uri: str, source: MigrationCredential) -> None:
        parsed = urlparse(uri)
        self.assertEqual(parsed.scheme, "otpauth")
        # Only the secret and the declared security parameters may appear.
        q = query(uri)
        self.assertEqual(q["secret"], [source.secret])
        expected_keys = {"secret"} | ({"issuer"} if source.issuer is not None else set())
        if source.type == "hotp":
            expected_keys.add("counter")
        self.assertEqual(set(q), expected_keys, "label text leaked into the query parameter structure")
        if source.issuer is not None:
            self.assertEqual(q["issuer"], [source.issuer])
            self.assertEqual(_unquote(label(uri)[0]), source.issuer)
        self.assertEqual(_unquote(label(uri)[1]), source.name)

    def test_label_characters_stay_in_the_label(self):
        for name in self.NAMES:
            for issuer in self.ISSUERS:
                for kind in ("totp", "hotp"):
                    source = MigrationCredential(RFC_SECRET, name=name, issuer=issuer, type=kind, initial_count=0)
                    with self.subTest(name=name, issuer=issuer, kind=kind):
                        uri = source.build().provisioning_uri()
                        self._assert_clean_parameter_structure(uri, source)
                        migrated = parse(uri)
                        self.assertEqual(migrated.name, name)
                        self.assertEqual(migrated.issuer, issuer)
                        self.assert_parameters_preserved(source, migrated)
                        # Codes must be unchanged: the structure did not reinterpret anything.
                        self.assertEqual(migrated.at(0), source.build().at(0))

    def test_account_name_without_issuer_is_not_split_on_colon(self):
        # No issuer: the whole label is the account name; a literal ':' in it is
        # part of the name and must survive the trip. (The URI may percent-encode
        # it; what matters is the decoded account name.)
        for name in ("alice:admin", "a:b:c", "user:role=admin"):
            with self.subTest(name=name):
                source = MigrationCredential(RFC_SECRET, name=name, issuer=None)
                uri = source.build().provisioning_uri()
                migrated = parse(uri)
                self.assertEqual(migrated.name, name)
                self.assertIsNone(migrated.issuer)

    def test_issuer_colon_is_encoded_not_a_second_separator(self):
        source = MigrationCredential(RFC_SECRET, name="alice", issuer="Corp: Ltd")
        uri = source.build().provisioning_uri()
        raw_issuer, raw_account = label(uri)
        self.assertEqual(_unquote(raw_issuer), "Corp: Ltd")
        self.assertEqual(_unquote(raw_account), "alice")
        migrated = parse(uri)
        self.assertEqual(migrated.issuer, "Corp: Ltd")
        self.assertEqual(migrated.name, "alice")

    def test_encoded_colon_in_label_does_not_become_separator(self):
        # %3A inside the issuer/account is data, not the issuer:account separator.
        uri = f"otpauth://totp/{quote('Team: Alpha', safe='')}:bob?secret={RFC_SECRET}&issuer={quote('Team: Alpha', safe='')}"
        migrated = parse(uri)
        self.assertEqual(migrated.issuer, "Team: Alpha")
        self.assertEqual(migrated.name, "bob")

    def test_slash_in_label_does_not_break_parsing(self):
        for name in ("team/alice", "/alice", "alice/"):
            with self.subTest(name=name):
                source = MigrationCredential(RFC_SECRET, name=name, issuer="Corp")
                uri = source.build().provisioning_uri()
                migrated = parse(uri)
                self.assertEqual(migrated.name, name)
                self.assertEqual(migrated.issuer, "Corp")


class IssuerConflictMigrationContract(unittest.TestCase):
    """Conflicting issuer declarations are ambiguous and must be rejected.

    The label issuer and the ``issuer`` query parameter are two declarations of
    the same fact. If they disagree (including merely-normalized disagreement,
    e.g. a '+' read as a space, or double-decoding), a provisioned credential
    would show one issuer while its parameters claim another; that is exactly
    the mismatch a migration must refuse to accept.
    """

    def test_matching_declarations_are_accepted(self):
        uri = f"otpauth://totp/Corp:alice?secret={RFC_SECRET}&issuer=Corp"
        migrated = parse(uri)
        self.assertEqual(migrated.issuer, "Corp")
        self.assertEqual(migrated.name, "alice")

    def test_disagreeing_declarations_are_rejected(self):
        # Each pair decodes to two genuinely different issuer strings with the
        # standard single decoding of each component (label via one percent
        # decode, query via parse_qsl, where '+' is a space). The disagreement
        # must be refused instead of silently picking one side.
        for raw_label_issuer, raw_query_issuer in (
            ("Corp", "Evil%20Corp"),
            ("Corp", "corp"),
            ("Corp", "Corp%20"),
            ("Corp", "Corp+Inc"),  # query '+' decodes to a space: "Corp Inc"
            ("A%2BB", "A+B"),  # label 'A+B' vs query 'A B'
            ("A%3AB", "A%253AB"),  # 'A:B' vs 'A%3AB' (one vs two decodes)
            ("Corp%2520Inc", "Corp%20Inc"),  # 'Corp%20Inc' vs 'Corp Inc'
            ("", "Corp"),  # empty label issuer vs declared issuer
        ):
            uri = raw_uri(f"{raw_label_issuer}:alice", f"issuer={raw_query_issuer}")
            with self.subTest(raw_label_issuer=raw_label_issuer, raw_query_issuer=raw_query_issuer):
                with self.assertRaises(ValueError):
                    parse(uri)

    def test_equivalent_declarations_are_accepted(self):
        # Same issuer once decoded: no ambiguity, must migrate.
        for raw_label_issuer, raw_query_issuer, expected in (
            ("Corp%20Inc", "Corp%20Inc", "Corp Inc"),
            ("A%3AB", "A%3AB", "A:B"),
            ("Corp%2520Inc", "Corp%2520Inc", "Corp%20Inc"),
        ):
            uri = raw_uri(f"{raw_label_issuer}:alice", f"issuer={raw_query_issuer}")
            with self.subTest(raw_label_issuer=raw_label_issuer):
                migrated = parse(uri)
                self.assertEqual(migrated.issuer, expected)
                self.assertEqual(migrated.name, "alice")

    def test_conflict_cannot_be_resolved_by_parameter_order(self):
        for first, second in (("Corp", "Evil"), ("Evil", "Corp")):
            uri = raw_uri("Corp:alice", f"issuer={first}&issuer={second}")
            with self.subTest(first=first, second=second):
                with self.assertRaises(ValueError):
                    parse(uri)

    def test_duplicate_issuer_parameter_is_rejected_even_when_equal(self):
        # Two declarations of one security parameter are ambiguous by shape.
        uri = f"otpauth://totp/Corp:alice?secret={RFC_SECRET}&issuer=Corp&issuer=Corp"
        with self.assertRaises(ValueError):
            parse(uri)


class SecurityParameterIntegrityContract(unittest.TestCase):
    """Security parameters must not be silently overridden or smuggled."""

    SECRET: ClassVar[str] = RFC_SECRET

    def test_duplicate_secret_is_rejected(self):
        for second in (RFC_SECRET, "JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP"):
            with self.subTest(second=second):
                uri = f"otpauth://totp/alice?secret={self.SECRET}&secret={second}"
                with self.assertRaises(ValueError):
                    parse(uri)

    def test_conflicting_algorithm_repetition_is_rejected(self):
        uri = f"otpauth://totp/alice?secret={self.SECRET}&algorithm=SHA1&algorithm=SHA256"
        with self.assertRaises(ValueError):
            parse(uri)

    def test_conflicting_digits_repetition_is_rejected(self):
        uri = f"otpauth://totp/alice?secret={self.SECRET}&digits=6&digits=8"
        with self.assertRaises(ValueError):
            parse(uri)

    def test_percent_encoded_parameter_name_does_not_bypass_duplicate_detection(self):
        # 's%65cret' and 'secret' name the same parameter; both must be seen.
        uri = f"otpauth://totp/alice?secret={self.SECRET}&%73ecret={self.SECRET}"
        with self.assertRaises(ValueError):
            parse(uri)

    def test_hotp_uri_cannot_be_accepted_with_a_period(self):
        # period belongs to TOTP; accepting it silently on hotp would imply a
        # verification parameter the HOTP credential does not have. Rejecting
        # (by validation or by failing construction) is required; silently
        # ignoring it in favor of the TOTP default is not.
        uri = f"otpauth://hotp/alice?secret={self.SECRET}&counter=0&period=60"
        with self.assertRaises((ValueError, TypeError)):
            parse(uri)

    def test_totp_uri_cannot_be_accepted_with_a_counter(self):
        uri = f"otpauth://totp/alice?secret={self.SECRET}&counter=5"
        with self.assertRaises((ValueError, TypeError)):
            parse(uri)

    def test_unknown_parameters_are_ignored_not_promoted(self):
        # Non-standard parameters are ignored per the Key URI Format, and they
        # must not alter the security parameters they resemble.
        uri = f"otpauth://totp/alice?secret={self.SECRET}&foo=digits%3D8&bar=%26secret%3DX"
        migrated = parse(uri)
        self.assertIsInstance(migrated, pyotp.TOTP)
        self.assertEqual(migrated.digits, 6)
        self.assertEqual(migrated.secret, self.SECRET)
        self.assertEqual(migrated.at(T0), totp_reference(self.SECRET, hashlib.sha1, 6, T0, 30))

    def test_invalid_algorithms_are_rejected(self):
        for value in ("sha1", "SHA-1", "SHA224", "md5"):
            with self.subTest(algorithm=value):
                uri = f"otpauth://totp/alice?secret={self.SECRET}&algorithm={value}"
                with self.assertRaises(ValueError):
                    parse(uri)

    def test_digits_outside_key_uri_range_are_rejected(self):
        for digits in (0, 5, 9, 10):
            with self.subTest(digits=digits):
                uri = f"otpauth://totp/alice?secret={self.SECRET}&digits={digits}"
                with self.assertRaises(ValueError):
                    parse(uri)


class UriEmissionContract(unittest.TestCase):
    """provisioning_uri() must only emit what parse_uri() can reconstruct.

    PyOTP accepts ``digits`` from 6 to 10, but the Key URI Format allows only
    6, 7 or 8. A credential the library supports but cannot legally represent
    must be refused at generation time; emitting ``digits=9``/``digits=10``
    produces a URI the library's own parser rejects, which is a failed
    migration rather than a usable one.
    """

    def test_legal_credential_parameters_are_representable_or_refused(self):
        cases: list[tuple[Any, dict[str, Any]]] = [
            (pyotp.TOTP, {"digits": 7}),  # representable: control case
            (pyotp.TOTP, {"digits": 9}),
            (pyotp.TOTP, {"digits": 10}),
            (pyotp.HOTP, {"digits": 9, "initial_count": 3}),
            (pyotp.HOTP, {"digits": 10, "initial_count": 3}),
        ]
        for otp_type, kwargs in cases:
            with self.subTest(otp_type=otp_type.__name__, **kwargs):
                source = otp_type(RFC_SECRET, name="alice", issuer="Corp", **kwargs)
                try:
                    uri = source.provisioning_uri()
                except ValueError:
                    # Refusing to emit an invalid Key URI is the acceptable
                    # alternative to a lossy URI.
                    continue
                try:
                    migrated = parse(uri)
                except ValueError as error:
                    self.fail(f"provisioning_uri emitted a URI its own parser rejects: {uri!r}: {error}")
                self.assertEqual(migrated.digits, source.digits)
                self.assertEqual(migrated.at(0), source.at(0))
                self.assertEqual(migrated.name, "alice")
                self.assertEqual(migrated.issuer, "Corp")


class SteamMigrationContract(MigrationContractMixin):
    """Steam credentials keep their custom encoder and 5-character codes."""

    SECRET: ClassVar[str] = "FMXNK4QEGKVPULRTADY6JIDK5VHUBGZW"
    EXPECTED: ClassVar[dict[int, str]] = {0: "C5V56", 30: "QJY8Y", 60: "R3WQY", 90: "JG3T3"}

    def test_steam_provisioning_uri_declares_its_encoder(self):
        # The encoder is a security parameter: it selects the custom-code
        # generator and the 5-character code length. A Steam URI that omits it
        # (or advertises a standard digits value) provisions a different
        # credential in any Key-URI-reading authenticator.
        source = pyotp.contrib.Steam(self.SECRET, name="alice", issuer="Steam")
        uri = source.provisioning_uri()
        self.assertEqual(urlparse(uri).netloc, "totp")
        self.assertEqual(query(uri).get("encoder"), ["steam"])
        self.assertEqual(query(uri)["issuer"], ["Steam"])
        self.assertEqual(_unquote(label(uri)[0]), "Steam")
        self.assertEqual(_unquote(label(uri)[1]), "alice")

    def test_steam_round_trip_preserves_encoder_and_codes(self):
        source = pyotp.contrib.Steam(self.SECRET, name="alice", issuer="Steam")
        migrated = parse(source.provisioning_uri())
        self.assertIs(type(migrated), pyotp.contrib.Steam)
        self.assertEqual(migrated.name, "alice")
        self.assertEqual(migrated.issuer, "Steam")
        for timestamp, code in self.EXPECTED.items():
            self.assertEqual(migrated.at(timestamp), code)
            self.assertEqual(source.at(timestamp), code)


class AlgorithmSemanticsContract(unittest.TestCase):
    """The algorithm named in the URI is the algorithm that verifies codes.

    RFC 6238 values from the standards corpus pin this down: a mis-mapped
    algorithm would parse fine yet accept the wrong codes.
    """

    RFC_VALUES: ClassVar[dict[Any, tuple[str, list[tuple[int, str]]]]] = {
        hashlib.sha1: (
            RFC_SECRET,
            [(59, "94287082"), (T0, "07081804"), (T1, "89005924"), (T2, "69279037")],
        ),
        hashlib.sha256: (
            SHA256_SECRET,
            [(59, "46119246"), (T0, "68084774"), (T1, "91819424"), (T2, "90698825")],
        ),
        hashlib.sha512: (
            SHA512_SECRET,
            [(59, "90693936"), (T0, "25091201"), (T1, "93441116"), (T2, "38618901")],
        ),
    }

    def test_rfc_vectors_survive_uri_migration(self):
        for digest, (secret, vectors) in self.RFC_VALUES.items():
            source = MigrationCredential(secret, name="alice", issuer="Corp", digest=digest, digits=8)
            migrated = parse(source.build().provisioning_uri())
            self.assertEqual(migrated.digest().name, digest().name)
            for timestamp, code in vectors:
                with self.subTest(algorithm=digest().name, timestamp=timestamp):
                    self.assertEqual(migrated.at(timestamp), code)

    def test_algorithm_in_uri_is_not_case_insensitive_guesswork(self):
        # The Key URI Format uses upper-case names; the parameter must be
        # interpreted as advertised, once.
        uri = f"otpauth://totp/alice?secret={SHA256_SECRET}&algorithm=SHA256&digits=8"
        migrated = parse(uri)
        self.assertEqual(migrated.digest().name, "sha256")
        self.assertEqual(migrated.at(59), "46119246")


class DefaultsContract(unittest.TestCase):
    """Absent parameters mean the Key URI defaults, and the defaults verify."""

    def test_totp_defaults(self):
        uri = f"otpauth://totp/alice?secret={RFC_SECRET}"
        migrated = parse(uri)
        self.assertEqual(migrated.digits, 6)
        self.assertEqual(migrated.digest().name, "sha1")
        self.assertEqual(migrated.interval, 30)
        self.assertEqual(migrated.at(T0), "081804")  # RFC 6238 SHA1 seed, 6-digit truncation
        self.assertEqual(migrated.timecode(T0), T0 // 30)

    def test_hotp_defaults_counter_zero(self):
        uri = f"otpauth://hotp/alice?secret={RFC_SECRET}"
        migrated = parse(uri)
        self.assertIsInstance(migrated, pyotp.HOTP)
        self.assertEqual(migrated.initial_count, 0)
        self.assertEqual(migrated.at(0), "755224")  # RFC 4226 counter 0
        self.assertEqual(migrated.at(9), "520489")


class ResumedMigrationContract(unittest.TestCase):
    """A migrated credential can be carried further without losing anything.

    Authenticators re-export; a second hop must be the identity function on
    identity, security parameters and codes, and the secret's wire encoding
    (including Base32 padding) must survive so a following hop decodes the
    same key bytes.
    """

    PADDED_SECRET: ClassVar[str] = base64.b32encode(bytes(range(16))).decode("ascii")
    PADDED_AT_T0: ClassVar[str] = "202570"

    def test_padded_base32_secret_migrates_byte_for_byte(self):
        source = MigrationCredential(self.PADDED_SECRET, name="alice", issuer="Corp")
        self.assertTrue(self.PADDED_SECRET.endswith("="), "test fixture must carry padding")
        uri = source.build().provisioning_uri()
        migrated = parse(uri)
        self.assertEqual(migrated.secret, self.PADDED_SECRET)
        self.assertEqual(migrated.byte_secret(), bytes(range(16)))
        self.assertEqual(migrated.at(T0), self.PADDED_AT_T0)
        self.assertEqual(parse(migrated.provisioning_uri()).byte_secret(), bytes(range(16)))

    def test_issuer_declared_only_in_label_migrates(self):
        # Some issuers write the issuer only into the label; the migrated
        # credential must still show it and re-export it consistently.
        uri = f"otpauth://totp/Corp:alice?secret={RFC_SECRET}"
        migrated = parse(uri)
        self.assertEqual((migrated.name, migrated.issuer), ("alice", "Corp"))
        reexported = parse(migrated.provisioning_uri())
        self.assertEqual((reexported.name, reexported.issuer), ("alice", "Corp"))
        self.assertEqual(migrated.at(T0), reexported.at(T0))

    def test_issuer_declared_only_in_query_migrates(self):
        uri = f"otpauth://totp/alice?secret={RFC_SECRET}&issuer=Corp"
        migrated = parse(uri)
        self.assertEqual((migrated.name, migrated.issuer), ("alice", "Corp"))
        reexported = parse(migrated.provisioning_uri())
        self.assertEqual((reexported.name, reexported.issuer), ("alice", "Corp"))
        self.assertEqual(migrated.at(T0), reexported.at(T0))

    def test_hotp_resume_keeps_counter_progress(self):
        source = MigrationCredential(RFC_SECRET, name="bob", issuer="Corp", type="hotp", initial_count=12)
        migrated = parse(parse(source.build().provisioning_uri()).provisioning_uri())
        self.assertEqual(migrated.initial_count, 12)
        self.assertEqual(migrated.at(0), hmac_code(RFC_SECRET, hashlib.sha1, 6, 12))
        self.assertEqual(migrated.at(1), hmac_code(RFC_SECRET, hashlib.sha1, 6, 13))


if __name__ == "__main__":
    unittest.main()
