// CLI unit tests for shared dense FP8 precision flags (--dense-fp8, --outer-attention-fp8, --fp8-head)
// and mutual-exclusion enforcement between --dense-fp8 and --outer-attention-fp8.
#include "serve/cli.h"

#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                 \
  } while (0)

ingine::serve::DensePrecisionFlags parse_ok(const std::vector<std::string>& args) {
  ingine::serve::DensePrecisionFlags flags;
  ingine::serve::ArgParser ap("test-prog", "test precision flags");
  ingine::serve::add_dense_precision_flags(ap, &flags);
  std::vector<std::string> owned = {"test-prog"};
  owned.insert(owned.end(), args.begin(), args.end());
  std::vector<char*> argv;
  argv.reserve(owned.size());
  for (std::string& s : owned) argv.push_back(s.data());
  ap.parse(int(argv.size()), argv.data());
  return flags;
}

struct ParseFailure {
  int exit_code = -1;
  std::string err;
};

ParseFailure parse_expect_fail(const std::vector<std::string>& args) {
  int pipefd[2];
  if (::pipe(pipefd) != 0) {
    std::perror("pipe");
    std::exit(1);
  }
  std::fflush(nullptr);
  const pid_t pid = ::fork();
  if (pid < 0) {
    std::perror("fork");
    std::exit(1);
  }
  if (pid == 0) {
    ::close(pipefd[0]);
    ::dup2(pipefd[1], STDERR_FILENO);
    ::close(pipefd[1]);
    ingine::serve::DensePrecisionFlags flags;
    ingine::serve::ArgParser ap("test-prog", "test precision flags");
    ingine::serve::add_dense_precision_flags(ap, &flags);
    std::vector<std::string> owned = {"test-prog"};
    owned.insert(owned.end(), args.begin(), args.end());
    std::vector<char*> argv;
    argv.reserve(owned.size());
    for (std::string& s : owned) argv.push_back(s.data());
    ap.parse(int(argv.size()), argv.data());
    std::_Exit(0);
  }
  ::close(pipefd[1]);
  ParseFailure res;
  char buf[512];
  ssize_t n = 0;
  while ((n = ::read(pipefd[0], buf, sizeof(buf))) > 0) res.err.append(buf, size_t(n));
  ::close(pipefd[0]);
  int status = 0;
  ::waitpid(pid, &status, 0);
  if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
  return res;
}

}  // namespace

int main() {
  // Defaults: all precision flags off.
  {
    const auto f = parse_ok({});
    CHECK(!f.dense_fp8 && !f.outer_attention_fp8 && !f.head_fp8);
  }

  // Individual flags.
  {
    const auto f = parse_ok({"--dense-fp8"});
    CHECK(f.dense_fp8 && !f.outer_attention_fp8 && !f.head_fp8);
  }
  {
    const auto f = parse_ok({"--outer-attention-fp8"});
    CHECK(!f.dense_fp8 && f.outer_attention_fp8 && !f.head_fp8);
  }
  {
    const auto f = parse_ok({"--fp8-head"});
    CHECK(!f.dense_fp8 && !f.outer_attention_fp8 && f.head_fp8);
  }

  // Independent --fp8-head combines cleanly with either attention mode.
  {
    const auto f = parse_ok({"--outer-attention-fp8", "--fp8-head"});
    CHECK(!f.dense_fp8 && f.outer_attention_fp8 && f.head_fp8);
  }
  {
    const auto f = parse_ok({"--dense-fp8", "--fp8-head"});
    CHECK(f.dense_fp8 && !f.outer_attention_fp8 && f.head_fp8);
  }

  // Mutual exclusion between --dense-fp8 and --outer-attention-fp8 in both orders and via prefixes.
  {
    const auto r = parse_expect_fail({"--dense-fp8", "--outer-attention-fp8"});
    CHECK(r.exit_code == 2);
    CHECK(r.err.find("not allowed with argument --dense-fp8") != std::string::npos);
  }
  {
    const auto r = parse_expect_fail({"--outer-attention-fp8", "--dense-fp8"});
    CHECK(r.exit_code == 2);
    CHECK(r.err.find("not allowed with argument --outer-attention-fp8") != std::string::npos);
  }
  {
    const auto r = parse_expect_fail({"--dense", "--outer-attention"});
    CHECK(r.exit_code == 2);
    CHECK(r.err.find("not allowed with argument --dense-fp8") != std::string::npos);
  }

  // Usage / help surface the mutual-exclusion group and new flags.
  {
    ingine::serve::DensePrecisionFlags flags;
    ingine::serve::ArgParser ap("test-prog", "test precision flags");
    ingine::serve::add_dense_precision_flags(ap, &flags);
    CHECK(ap.usage().find("[--dense-fp8 | --outer-attention-fp8]") != std::string::npos);
    CHECK(ap.help().find("--outer-attention-fp8") != std::string::npos);
    CHECK(ap.help().find("--fp8-head") != std::string::npos);
  }

  if (g_failures) {
    std::fprintf(stderr, "FAIL: %d checks failed\n", g_failures);
    return 1;
  }
  std::printf("PASS serve_cli\n");
  return 0;
}
