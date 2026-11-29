
import unittest
from unittest.mock import patch, Mock

from ma_ids.agents.file_integrity.os_verification import (
    verify_windows_authenticode,
    verify_linux_debian_package,
)


class TestOSVerification(unittest.TestCase):

    def test_windows_unsupported_on_linux(self):
        with patch(
            "ma_ids.agents.file_integrity.os_verification._is_platform",
            return_value=False,
        ):
            result = verify_windows_authenticode(
                r"C:\Windows\System32\example.dll"
            )

        self.assertEqual(result.status, "unsupported_platform")
        self.assertFalse(result.verified_signature)

    @patch(
        "ma_ids.agents.file_integrity.os_verification.subprocess.run"
    )
    @patch(
        "ma_ids.agents.file_integrity.os_verification.shutil.which"
    )
    @patch(
        "ma_ids.agents.file_integrity.os_verification.Path.is_file",
        return_value=True,
    )
    def test_valid_windows_signature(
        self, mock_exists, mock_which, mock_run
    ):
        mock_which.return_value = "powershell.exe"
        mock_run.return_value = Mock(
            returncode=0,
            stdout='{"Status":"Valid"}',
        )

        with patch(
            "ma_ids.agents.file_integrity.os_verification._is_platform",
            return_value=True,
        ):
            result = verify_windows_authenticode(
                r"C:\test\app.exe"
            )

        self.assertEqual(result.status, "valid")
        self.assertTrue(result.verified_signature)

    @patch(
        "ma_ids.agents.file_integrity.os_verification.subprocess.run"
    )
    @patch(
        "ma_ids.agents.file_integrity.os_verification.shutil.which"
    )
    @patch(
        "ma_ids.agents.file_integrity.os_verification.Path.is_file",
        return_value=True,
    )
    def test_invalid_windows_signature(
        self, mock_exists, mock_which, mock_run
    ):
        mock_which.return_value = "powershell.exe"
        mock_run.return_value = Mock(
            returncode=0,
            stdout='{"Status":"HashMismatch"}',
        )

        with patch(
            "ma_ids.agents.file_integrity.os_verification._is_platform",
            return_value=True,
        ):
            result = verify_windows_authenticode(
                r"C:\test\app.exe"
            )

        self.assertEqual(result.status, "invalid")
        self.assertFalse(result.verified_signature)

    @patch(
        "ma_ids.agents.file_integrity.os_verification.subprocess.run"
    )
    @patch(
        "ma_ids.agents.file_integrity.os_verification.shutil.which"
    )
    @patch(
        "ma_ids.agents.file_integrity.os_verification.Path.is_file",
        return_value=True,
    )
    def test_linux_package_no_discrepancy(
        self, mock_exists, mock_which, mock_run
    ):
        mock_which.return_value = "/usr/bin/dpkg"
        mock_run.side_effect = [
            Mock(returncode=0, stdout="coreutils: /bin/ls"),
            Mock(returncode=0, stdout=""),
        ]

        with patch(
            "ma_ids.agents.file_integrity.os_verification._is_platform",
            return_value=True,
        ):
            result = verify_linux_debian_package("/bin/ls")

        self.assertEqual(
            result.status, "no_discrepancy_reported"
        )
        self.assertFalse(result.integrity_discrepancy)

    @patch(
        "ma_ids.agents.file_integrity.os_verification.subprocess.run"
    )
    @patch(
        "ma_ids.agents.file_integrity.os_verification.shutil.which"
    )
    @patch(
        "ma_ids.agents.file_integrity.os_verification.Path.is_file",
        return_value=True,
    )
    def test_linux_discrepancy(
        self, mock_exists, mock_which, mock_run
    ):
        mock_which.return_value = "/usr/bin/dpkg"
        mock_run.side_effect = [
            Mock(returncode=0, stdout="pkg: /bin/example"),
            Mock(returncode=1, stdout="??5?????? /bin/example"),
        ]

        with patch(
            "ma_ids.agents.file_integrity.os_verification._is_platform",
            return_value=True,
        ):
            result = verify_linux_debian_package("/bin/example")

        self.assertEqual(result.status, "discrepancy_reported")
        self.assertTrue(result.integrity_discrepancy)


    @patch(
        "ma_ids.agents.file_integrity.os_verification.subprocess.run"
    )
    @patch(
        "ma_ids.agents.file_integrity.os_verification.shutil.which"
    )
    @patch(
        "ma_ids.agents.file_integrity.os_verification.Path.is_file",
        return_value=True,
    )
    def test_verifies_actual_owning_package(
        self, mock_exists, mock_which, mock_run
    ):
        mock_which.return_value = "/usr/bin/dpkg"
        mock_run.side_effect = [
            Mock(
                returncode=0,
                stdout="coreutils-from-uutils: /usr/bin/ls\n",
            ),
            Mock(returncode=0, stdout="", stderr=""),
        ]

        result = verify_linux_debian_package("/usr/bin/ls")

        self.assertEqual(
            result.status, "no_discrepancy_reported"
        )
        self.assertEqual(
            mock_run.call_args_list[1].args[0],
            ["dpkg", "--verify", "coreutils-from-uutils"],
        )


if __name__ == "__main__":
    unittest.main()
