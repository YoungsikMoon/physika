// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "intent.h"
#include <filesystem>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace physika::core {
// The OS releases ownership even if the writer is killed. On POSIX
// the sidecar can remain. Check its identity after taking the lock in
// case the previous owner retired it while we were opening it.
struct WriterLock {
  WriterLock(const WriterLock &) = delete;
  WriterLock &operator=(const WriterLock &) = delete;
  std::filesystem::path path;
#ifdef _WIN32
  HANDLE handle;
  ~WriterLock() { CloseHandle(handle); }
#else
  int fd;
  ~WriterLock() { ::close(fd); }
#endif
  explicit WriterLock(std::filesystem::path output, const std::string &module) : path(output.concat(".lock")) {
#ifdef _WIN32
    handle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE | DELETE, 0, nullptr,
                         OPEN_ALWAYS, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle != INVALID_HANDLE_VALUE) {
      // Exclusive sharing controls ownership. Only our own newly
      // created sidecar may be deleted at close.
      if (GetLastError() != ERROR_ALREADY_EXISTS) {
        FILE_DISPOSITION_INFO info{TRUE};
        SetFileInformationByHandle(handle, FileDispositionInfo, &info, sizeof(info));
      }
      return;
    }
#else
    // Linux can reject O_CREAT on a teammate's existing file in a
    // sticky directory even when the file is writable by both users.
    constexpr int flags = O_RDWR | O_NOFOLLOW;
    for (;;) {
      fd = ::open(path.c_str(), flags);
      if (fd >= 0 || errno != ENOENT) break;
      // Inherit the directory ACL and the writer's creation mask.
      fd = ::open(path.c_str(), flags | O_CREAT | O_EXCL, 0666);
      if (fd >= 0 || errno != EEXIST) break;
    }
    if (fd < 0 && (errno == EACCES || errno == EPERM))
      throw Error(module+".lock", "No permission to open the "+module+" output lock",
                  "Check the shared folder and lock file permissions.", path.string());
    if (fd >= 0) {
      struct stat file{}, link{};
      if (!flock(fd, LOCK_EX | LOCK_NB) && !fstat(fd, &file) && !lstat(path.c_str(), &link) &&
          file.st_dev == link.st_dev && file.st_ino == link.st_ino) return;
      ::close(fd);
    }
#endif
    throw Error(module+".lock", "Cannot lock "+module+" output", "Check for another writer");
  }
};
} // namespace physika::core
