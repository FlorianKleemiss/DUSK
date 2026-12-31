#include "dusk/external.hpp"

#include <cstdio>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <csignal>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace dusk {
namespace {

/// A program and the two ends of its standard input and output
class Child {
 public:
  explicit Child(const std::string& command) {
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE in = nullptr, out = nullptr;
    if (!CreatePipe(&in, &to_, &sa, 0) || !CreatePipe(&from_, &out, &sa, 0)) throw std::runtime_error("external forces: no pipe");
    SetHandleInformation(to_, HANDLE_FLAG_INHERIT, 0), SetHandleInformation(from_, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOW si{};
    si.cb = sizeof si, si.dwFlags = STARTF_USESTDHANDLES, si.hStdInput = in, si.hStdOutput = out, si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION pi{};
    std::wstring line((std::size_t)MultiByteToWideChar(CP_UTF8, 0, command.c_str(), -1, nullptr, 0), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, command.c_str(), -1, line.data(), (int)line.size());
    const BOOL ok = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(in), CloseHandle(out);
    if (!ok) {
      CloseHandle(to_), CloseHandle(from_);
      throw std::runtime_error("external forces: cannot start: " + command);
    }
    CloseHandle(pi.hThread), process_ = pi.hProcess;
#else
    int s[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, s) != 0) throw std::runtime_error("external forces: no socket");
#ifdef SO_NOSIGPIPE
    const int on = 1;
    setsockopt(s[0], SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
#endif
    pid_ = fork();
    if (pid_ < 0) {
      close(s[0]), close(s[1]);
      throw std::runtime_error("external forces: cannot start: " + command);
    }
    if (pid_ == 0) {
      dup2(s[1], 0), dup2(s[1], 1);
      close(s[0]), close(s[1]);
      execl("/bin/sh", "sh", "-c", command.c_str(), (char*)nullptr);
      _exit(127);
    }
    close(s[1]), socket_ = s[0];
#endif
  }
  Child(const Child&) = delete;
  Child& operator=(const Child&) = delete;
  ~Child() {
#ifdef _WIN32
    CloseHandle(to_);
    if (WaitForSingleObject(process_, 5000) != WAIT_OBJECT_0) TerminateProcess(process_, 1);
    CloseHandle(from_), CloseHandle(process_);
#else
    shutdown(socket_, SHUT_WR);
    int status = 0, waited = 0;
    while (waitpid(pid_, &status, WNOHANG) == 0) {
      if (++waited == 500) kill(pid_, SIGKILL);
      usleep(10000);
    }
    close(socket_);
#endif
  }

  void write(const std::string& s) {
    for (std::size_t done = 0; done < s.size();) {
#ifdef _WIN32
      DWORD n = 0;
      if (!WriteFile(to_, s.data() + done, (DWORD)(s.size() - done), &n, nullptr)) ended();
#else
#ifdef MSG_NOSIGNAL
      const ssize_t n = send(socket_, s.data() + done, s.size() - done, MSG_NOSIGNAL);
#else
      const ssize_t n = send(socket_, s.data() + done, s.size() - done, 0);
#endif
      if (n <= 0) ended();
#endif
      done += (std::size_t)n;
    }
  }

  std::string line() {
    for (;;) {
      if (const std::size_t end = buffer_.find('\n', seen_); end != std::string::npos) {
        std::string l = buffer_.substr(0, end);
        buffer_.erase(0, end + 1), seen_ = 0;
        if (!l.empty() && l.back() == '\r') l.pop_back();
        return l;
      }
      seen_ = buffer_.size();
      char b[4096];
#ifdef _WIN32
      DWORD n = 0;
      if (!ReadFile(from_, b, sizeof b, &n, nullptr) || n == 0) ended();
#else
      const ssize_t n = read(socket_, b, sizeof b);
      if (n <= 0) ended();
#endif
      buffer_.append(b, (std::size_t)n);
    }
  }

  /// The rest of the next line that begins with one of the two words, and which one it was
  std::pair<int, std::string> answer(const std::string& a, const std::string& b) {
    for (;;) {
      const std::string l = line();
      if (l.rfind(a + " ", 0) == 0) return {0, l.substr(a.size() + 1)};
      if (l.rfind(b + " ", 0) == 0) return {1, l.substr(b.size() + 1)};
      last_ = l.empty() ? last_ : l;
    }
  }

 private:
  [[noreturn]] void ended() const {
    throw std::runtime_error("external forces: the program has ended" + (last_.empty() ? std::string() : "; its last line: " + last_));
  }
  std::string buffer_, last_;
  std::size_t seen_ = 0;  // of the buffer, without a line end
#ifdef _WIN32
  HANDLE to_ = nullptr, from_ = nullptr, process_ = nullptr;
#else
  int socket_ = -1;
  pid_t pid_ = -1;
#endif
};

struct Program {
  explicit Program(const std::string& command) : child(command) {
    const auto [error, rest] = child.answer("dusk-forces", "error");
    if (error) throw std::runtime_error("external forces: " + rest);
    if (rest != "1" && rest.rfind("1 ", 0) != 0) throw std::runtime_error("external forces: the program speaks another version: " + rest);
  }
  // ponytail: one structure at a time; several per request would let a GPU work on a batch of the search at once
  EnergyGradient operator()(const Molecule& m) {
    const std::lock_guard<std::mutex> turn(mutex);
    const std::size_t n = m.atoms.size();
    std::string s = "structure " + std::to_string(n) + " " + std::to_string(m.charge) + " " + std::to_string(m.multiplicity) + "\n";
    char b[128];
    for (const auto& a : m.atoms) std::snprintf(b, sizeof b, "%d %.17g %.17g %.17g\n", a.Z, a.position[0], a.position[1], a.position[2]), s += b;
    child.write(s);
    const auto [error, rest] = child.answer("energy", "error");
    if (error) throw std::runtime_error("external forces: " + rest);
    EnergyGradient e{0, Matrix(n, 3)};
    std::istringstream first(rest);
    bool ok = (bool)(first >> e.energy);
    for (std::size_t i = 0; i < n && ok; ++i) {
      std::istringstream g(child.line());
      ok = (bool)(g >> e.gradient(i, 0) >> e.gradient(i, 1) >> e.gradient(i, 2));
    }
    if (!ok) throw std::runtime_error("external forces: an answer that is not an energy and natom lines of three numbers");
    return e;
  }
  Child child;
  std::mutex mutex;
};

}  // namespace

EnergyGradientFunction external_forces(const std::string& command) {
  const auto p = std::make_shared<Program>(command);
  return [p](const Molecule& m) { return (*p)(m); };
}

}  // namespace dusk
