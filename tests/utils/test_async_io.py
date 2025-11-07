import asyncio
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from src.utils.async_io import AsyncBatchProcessor, AsyncFileManager, sync_to_async


class TestAsyncFileManager:
    @pytest.mark.asyncio
    async def test_read_write_file(self, tmp_path):
        file_path = tmp_path / "test.txt"
        content = "Hello, async world!"

        await AsyncFileManager.write_file(str(file_path), content)
        read_content = await AsyncFileManager.read_file(str(file_path))

        assert content == read_content

    @pytest.mark.asyncio
    async def test_read_write_binary_file(self, tmp_path):
        file_path = tmp_path / "test.bin"
        content = b"\x01\x02\x03"

        await AsyncFileManager.write_binary(str(file_path), content)
        read_content = await AsyncFileManager.read_binary(str(file_path))

        assert content == read_content

    @pytest.mark.asyncio
    async def test_file_exists(self, tmp_path):
        existing_file = tmp_path / "exists.txt"
        existing_file.touch()
        non_existing_file = tmp_path / "not_exists.txt"

        assert await AsyncFileManager.file_exists(str(existing_file))
        assert not await AsyncFileManager.file_exists(str(non_existing_file))

    @pytest.mark.asyncio
    async def test_is_file(self, tmp_path):
        file_path = tmp_path / "file.txt"
        file_path.touch()
        dir_path = tmp_path / "dir"
        dir_path.mkdir()

        assert await AsyncFileManager.is_file(str(file_path))
        assert not await AsyncFileManager.is_file(str(dir_path))

    @pytest.mark.asyncio
    async def test_is_dir(self, tmp_path):
        file_path = tmp_path / "file.txt"
        file_path.touch()
        dir_path = tmp_path / "dir"
        dir_path.mkdir()

        assert not await AsyncFileManager.is_dir(str(file_path))
        assert await AsyncFileManager.is_dir(str(dir_path))

    @pytest.mark.asyncio
    async def test_mkdir(self, tmp_path):
        dir_path = tmp_path / "new_dir"
        await AsyncFileManager.mkdir(str(dir_path))
        assert dir_path.is_dir()

    @pytest.mark.asyncio
    async def test_mkdir_with_parents(self, tmp_path):
        dir_path = tmp_path / "parent" / "child"
        await AsyncFileManager.mkdir(str(dir_path), parents=True)
        assert dir_path.is_dir()

    @pytest.mark.asyncio
    async def test_list_files(self, tmp_path):
        (tmp_path / "file1.txt").touch()
        (tmp_path / "file2.log").touch()
        (tmp_path / "subdir").mkdir()
        (tmp_path / "subdir" / "file3.txt").touch()

        files = await AsyncFileManager.list_files(str(tmp_path))
        assert set(files) == {"file1.txt", "file2.log", "subdir"}

    @pytest.mark.asyncio
    async def test_list_files_with_pattern(self, tmp_path):
        (tmp_path / "file1.txt").touch()
        (tmp_path / "file2.log").touch()
        (tmp_path / "subdir").mkdir()
        (tmp_path / "subdir" / "file3.txt").touch()

        # Note: aiofiles.os.listdir doesn't support patterns, so we use pathlib
        # This test is for the pattern logic in the list_files method
        files = await AsyncFileManager.list_files(str(tmp_path), pattern="*.txt")
        assert set(str(Path(f).name) for f in files) == {"file1.txt"}

    @pytest.mark.asyncio
    async def test_remove_file(self, tmp_path):
        file_path = tmp_path / "to_remove.txt"
        file_path.touch()
        assert file_path.exists()

        await AsyncFileManager.remove_file(str(file_path))
        assert not file_path.exists()

    @pytest.mark.asyncio
    async def test_read_nonexistent_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            await AsyncFileManager.read_file(str(tmp_path / "nonexistent.txt"))

    @pytest.mark.asyncio
    async def test_write_to_protected_dir(self, tmp_path):
        # This test is OS-dependent and might need adjustment
        # On POSIX, creating a directory with mode 0o555 makes it read-only
        if os.name == "posix":
            protected_dir = tmp_path / "protected_dir"
            protected_dir.mkdir(mode=0o555, exist_ok=True)
            with pytest.raises(PermissionError):
                await AsyncFileManager.write_file(str(protected_dir / "test.txt"), "content")

    @pytest.mark.asyncio
    @patch("aiofiles.open", side_effect=IOError("Disk full"))
    async def test_read_file_raises_exception(self, mock_open):
        with pytest.raises(IOError):
            await AsyncFileManager.read_file("any/path")

    @pytest.mark.asyncio
    @patch("aiofiles.open", side_effect=IOError("Disk full"))
    async def test_write_file_raises_exception(self, mock_open):
        with pytest.raises(IOError):
            await AsyncFileManager.write_file("any/path", "content")

    @pytest.mark.asyncio
    @patch("aiofiles.os.mkdir", side_effect=OSError("Permission denied"))
    async def test_mkdir_raises_exception(self, mock_mkdir):
        with pytest.raises(OSError):
            await AsyncFileManager.mkdir("any/path", parents=False)

    @pytest.mark.asyncio
    @patch("aiofiles.os.listdir", side_effect=OSError("Permission denied"))
    async def test_list_files_raises_exception(self, mock_listdir):
        with pytest.raises(OSError):
            await AsyncFileManager.list_files("any/path")

    @pytest.mark.asyncio
    @patch("aiofiles.os.remove", side_effect=OSError("Permission denied"))
    async def test_remove_file_raises_exception(self, mock_remove):
        with pytest.raises(OSError):
            await AsyncFileManager.remove_file("any/path")


class TestAsyncBatchProcessor:
    @pytest.mark.asyncio
    async def test_gather_results(self):
        async def sample_task(delay, result):
            await asyncio.sleep(delay)
            return result

        tasks = [
            asyncio.create_task(sample_task(0.01, "A")),
            asyncio.create_task(sample_task(0.02, "B")),
        ]

        results = await AsyncBatchProcessor.gather_results(tasks)
        assert set(results) == {"A", "B"}

    @pytest.mark.asyncio
    async def test_batch_read_files(self, tmp_path):
        file1 = tmp_path / "file1.txt"
        file2 = tmp_path / "file2.txt"

        await AsyncFileManager.write_file(str(file1), "content1")
        await AsyncFileManager.write_file(str(file2), "content2")

        contents = await AsyncBatchProcessor.batch_read_files([str(file1), str(file2)])
        assert set(contents) == {"content1", "content2"}

    @pytest.mark.asyncio
    async def test_batch_operations(self):
        counter = 0

        async def increment():
            nonlocal counter
            await asyncio.sleep(0.01)
            counter += 1
            return counter

        operations = [increment, increment, increment]
        results = await AsyncBatchProcessor.batch_operations(operations, max_concurrent=2)

        assert counter == 3
        assert set(results) == {1, 2, 3}


class TestSyncToAsync:
    def test_sync_to_async(self):
        def sync_add(a, b):
            return a + b

        async_add = sync_to_async(sync_add)

        async def run_test():
            result = await async_add(2, 3)
            assert result == 5

        asyncio.run(run_test())
