"""Unit tests for the PII masking module (pure logic, no I/O).

CLAUDE.md: PII is masked *before* anything reaches logs, analytics or error
trackers, so these expectations are the contract every sink relies on.
"""

import unittest

from agent_a2a.observability.masking import (
    mask_content,
    mask_email,
    mask_event,
    mask_iban,
    mask_national_id,
    mask_phone,
    mask_secret,
    mask_text,
    mask_value,
)


class MaskHelpersTests(unittest.TestCase):
    def test_mask_email_keeps_only_the_local_initial(self) -> None:
        self.assertEqual(mask_email('jan.kowalski@example.com'), 'j***@***.***')

    def test_mask_email_without_a_domain_is_fully_redacted(self) -> None:
        self.assertEqual(mask_email('jan.kowalski'), '***')

    def test_mask_email_with_an_empty_local_part_still_masks_the_domain(self) -> None:
        self.assertEqual(mask_email('@example.com'), '***@***.***')

    def test_mask_phone_keeps_the_first_and_last_two_digits(self) -> None:
        self.assertEqual(mask_phone('+48 601 234 567'), '48***67')

    def test_mask_phone_redacts_short_numbers_entirely(self) -> None:
        self.assertEqual(mask_phone('123'), '***')

    def test_mask_iban_ignores_spacing_and_case(self) -> None:
        self.assertEqual(
            mask_iban('pl61 1020 1026 0000 0422 7020 111'),
            'PL61***0111',
        )

    def test_mask_iban_redacts_short_values_entirely(self) -> None:
        self.assertEqual(mask_iban('PL'), '***')

    def test_mask_national_id_keeps_the_first_three_and_last_two_digits(self) -> None:
        self.assertEqual(mask_national_id('AL 123 456 789'), '123***89')

    def test_mask_national_id_redacts_short_values_entirely(self) -> None:
        self.assertEqual(mask_national_id('12'), '***')

    def test_mask_secret_discloses_nothing_about_length(self) -> None:
        self.assertEqual(mask_secret('a-very-long-token'), '***')


class MaskValueTests(unittest.TestCase):
    def test_sensitive_keys_are_redacted_regardless_of_value_shape(self) -> None:
        self.assertEqual(mask_value('api_key', 'sk-live-123'), '***')
        self.assertEqual(mask_value('Authorization', 'Bearer abc'), '***')
        self.assertEqual(mask_value('access-key', 'opaque'), '***')

    def test_keys_ending_in_secret_or_key_are_redacted(self) -> None:
        self.assertEqual(mask_value('webhook_secret', 'shh'), '***')
        self.assertEqual(mask_value('signing_key', 'shh'), '***')

    def test_non_string_values_under_a_sensitive_key_are_redacted(self) -> None:
        self.assertEqual(mask_value('token', 12345), '***')

    def test_non_string_values_under_an_unknown_key_pass_through(self) -> None:
        self.assertEqual(mask_value('latency_ms', 12), 12)

    def test_none_is_left_alone(self) -> None:
        self.assertIsNone(mask_value('token', None))

    def test_string_values_are_masked_by_pattern(self) -> None:
        self.assertEqual(mask_value('contact', 'jan@example.com'), 'j***@***.***')
        self.assertEqual(
            mask_value('contact', 'PL6110201026000004227020111'), 'PL61***0111'
        )
        self.assertEqual(mask_value('contact', '+48601234567'), '48***67')
        # A bare 11-digit string matches the phone pattern first; both patterns
        # redact it, so the shape that survives is the phone one.
        self.assertEqual(mask_value('contact', '12345678901'), '12***01')

    def test_unknown_keys_with_plain_values_pass_through(self) -> None:
        self.assertEqual(mask_value('task_state', 'completed'), 'completed')


class MaskEventTests(unittest.TestCase):
    def test_nested_dicts_and_lists_of_dicts_are_masked(self) -> None:
        event = {
            'event': 'request',
            'message': {'token': 'abc', 'state': 'ok'},
            'parts': [{'text': 'jan@example.com'}, 'plain'],
        }
        masked = mask_event(event)

        self.assertEqual(masked['event'], 'request')
        self.assertEqual(masked['message'], {'token': '***', 'state': 'ok'})
        self.assertEqual(masked['parts'], [{'text': 'j***@***.***'}, 'plain'])

    def test_masking_does_not_mutate_the_source_event(self) -> None:
        event = {'token': 'abc'}
        mask_event(event)

        self.assertEqual(event, {'token': 'abc'})


class MaskTextTests(unittest.TestCase):
    def test_emails_and_ibans_inside_free_text_are_masked(self) -> None:
        text = 'user jan@example.com holds PL6110201026000004227020111'
        self.assertEqual(
            mask_text(text),
            'user j***@***.*** holds PL61***0111',
        )

    def test_text_without_pii_is_unchanged(self) -> None:
        self.assertEqual(mask_text('nothing to see'), 'nothing to see')


class MaskContentTests(unittest.TestCase):
    def test_empty_content_stays_empty(self) -> None:
        self.assertEqual(mask_content(''), '')

    def test_default_preview_discloses_only_the_length(self) -> None:
        self.assertEqual(mask_content('secret user document'), '<20 chars>')

    def test_keep_truncates_to_a_prefix(self) -> None:
        self.assertEqual(mask_content('abcdef', keep=3), 'abc…')


if __name__ == '__main__':
    unittest.main(verbosity=2)
