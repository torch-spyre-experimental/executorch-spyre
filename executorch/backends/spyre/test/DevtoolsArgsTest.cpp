// Copyright 2026 The Torch-Spyre / ExecuTorch-Spyre Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Host-only tests for the runners' devtools flag parser
// (spyre_runner/devtools_args.h). The header has no ExecuTorch / torch / Spyre
// dependency, so this builds and runs on any host.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "spyre_runner/devtools_args.h"

namespace spyre_runner {
namespace {

struct Parsed {
  bool ok;
  DevtoolsOptions opt;
  std::vector<std::string> rest;
  std::vector<std::size_t> kept;
  std::string err;
};

Parsed parse(std::vector<std::string> args) {
  Parsed p;
  p.ok = parse_devtools_flags(&args, &p.opt, &p.err, &p.kept);
  p.rest = args;
  return p;
}

TEST(DevtoolsArgs, NoFlagsLeavesArgumentsAlone) {
  const auto p = parse({"artifacts_dir"});
  ASSERT_TRUE(p.ok);
  EXPECT_FALSE(p.opt.enabled());
  EXPECT_FALSE(p.opt.saw_flag);
  EXPECT_EQ(p.rest, std::vector<std::string>({"artifacts_dir"}));
  EXPECT_EQ(p.kept, std::vector<std::size_t>({0}));
}

TEST(DevtoolsArgs, EmptyArgsIsFine) {
  const auto p = parse({});
  ASSERT_TRUE(p.ok);
  EXPECT_TRUE(p.rest.empty());
  EXPECT_FALSE(p.opt.enabled());
}

TEST(DevtoolsArgs, ParsesAllThreeFlagsAndKeepsPositionalDir) {
  const auto p = parse({"--etdump_path", "/tmp/m.etdp", "--debug_buffer_size",
                        "4096", "--debug_level", "intermediates", "dir"});
  ASSERT_TRUE(p.ok);
  EXPECT_TRUE(p.opt.enabled());
  EXPECT_TRUE(p.opt.saw_flag);
  EXPECT_EQ(p.opt.etdump_path, "/tmp/m.etdp");
  EXPECT_EQ(p.opt.debug_buffer_size, 4096u);
  EXPECT_EQ(p.opt.debug_level, DebugLevel::kIntermediates);
  EXPECT_EQ(p.rest, std::vector<std::string>({"dir"}));
  EXPECT_EQ(p.kept, std::vector<std::size_t>({6}));
}

TEST(DevtoolsArgs, AcceptsEqualsForm) {
  const auto p =
      parse({"--etdump_path=/tmp/x.etdp", "--debug_level=outputs", "dir"});
  ASSERT_TRUE(p.ok);
  EXPECT_EQ(p.opt.etdump_path, "/tmp/x.etdp");
  EXPECT_EQ(p.opt.debug_level, DebugLevel::kOutputs);
  EXPECT_EQ(p.rest, std::vector<std::string>({"dir"}));
}

TEST(DevtoolsArgs, FlagsMayFollowOrSplitOtherArguments) {
  // spyre_llm_runner has its own flags; devtools flags interleave freely and
  // the others keep their order.
  const auto p = parse({"--pte", "m.pte", "--etdump_path", "e.etdp", "--mode",
                        "runner", "--debug_level", "none"});
  ASSERT_TRUE(p.ok);
  EXPECT_EQ(p.rest, std::vector<std::string>(
                        {"--pte", "m.pte", "--mode", "runner"}));
  EXPECT_EQ(p.kept, std::vector<std::size_t>({0, 1, 4, 5}));
  EXPECT_EQ(p.opt.debug_level, DebugLevel::kNone);
}

TEST(DevtoolsArgs, DefaultsWhenOnlyEtdumpPathGiven) {
  const auto p = parse({"--etdump_path", "e.etdp"});
  ASSERT_TRUE(p.ok);
  EXPECT_EQ(p.opt.debug_buffer_size, 16u << 20);
  EXPECT_EQ(p.opt.debug_level, DebugLevel::kNone);
}

TEST(DevtoolsArgs, RejectsMissingValue) {
  for (const char* flag :
       {"--etdump_path", "--debug_buffer_size", "--debug_level"}) {
    const auto p = parse({flag});
    EXPECT_FALSE(p.ok) << flag;
    EXPECT_NE(p.err.find("missing value"), std::string::npos) << p.err;
  }
}

TEST(DevtoolsArgs, RejectsBadBufferSize) {
  for (const char* bad : {"abc", "-1", "0", "12x", "", "1.5", "+4"}) {
    const auto p =
        parse({"--etdump_path", "e", "--debug_buffer_size", bad});
    EXPECT_FALSE(p.ok) << "'" << bad << "'";
    EXPECT_NE(p.err.find("--debug_buffer_size"), std::string::npos) << p.err;
  }
}

TEST(DevtoolsArgs, RejectsBadDebugLevel) {
  const auto p = parse({"--etdump_path", "e", "--debug_level", "verbose"});
  EXPECT_FALSE(p.ok);
  EXPECT_NE(p.err.find("none|outputs|intermediates"), std::string::npos);
}

TEST(DevtoolsArgs, DebugLevelNeedsEtdumpPath) {
  const auto p = parse({"--debug_level", "outputs"});
  EXPECT_FALSE(p.ok);
  EXPECT_NE(p.err.find("needs --etdump_path"), std::string::npos);
}

TEST(DevtoolsArgs, DebugLevelNoneAloneIsAccepted) {
  const auto p = parse({"--debug_level", "none", "dir"});
  ASSERT_TRUE(p.ok);
  EXPECT_FALSE(p.opt.enabled());
  EXPECT_TRUE(p.opt.saw_flag);
}

TEST(DevtoolsArgs, RejectsEmptyEtdumpPath) {
  EXPECT_FALSE(parse({"--etdump_path="}).ok);
  EXPECT_FALSE(parse({"--etdump_path", ""}).ok);
}

TEST(DevtoolsArgs, UnrelatedDoubleDashArgumentsPassThrough) {
  const auto p = parse({"--etdump_pathX", "--max-new=4", "--prompt=a=b"});
  ASSERT_TRUE(p.ok);
  EXPECT_FALSE(p.opt.saw_flag);
  EXPECT_EQ(p.rest.size(), 3u);
}

}  // namespace
}  // namespace spyre_runner
