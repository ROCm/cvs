#!/bin/bash
# Test script for CVS package
# This script tests the cvs list, generate, copy-config, consolidate-report, monitor, exec and k8s-job commands

# Use the CVS environment variable if set, otherwise default to 'cvs'
CVS="${CVS:-cvs}"

echo "Testing cvs commands..."
echo "===================="
echo ""

FAILED_TESTS=()
PASSED_TESTS=()
PIDS=()
TEST_NAMES=()
TEST_COMMANDS=()

# Function to run a test in background
run_test() {
    local test_name="$1"
    local command="$2"

    echo "Testing: $test_name"
    echo "Command: $command"

    # Run command in background and capture PID
    eval "$command" > /tmp/test_output_$$_$BASHPID 2>&1 &
    local pid=$!
    PIDS+=($pid)
    TEST_NAMES+=("$test_name")
    TEST_COMMANDS+=("$command")
    echo "Started test (PID: $pid)"
    echo ""
}

# Function to collect results from completed tests
collect_results() {
    local num_tests=${#PIDS[@]}
    for ((i=0; i<num_tests; i++)); do
        local pid=${PIDS[$i]}
        local test_name="${TEST_NAMES[$i]}"
        local command="${TEST_COMMANDS[$i]}"
        local output_file="/tmp/test_output_$$_$pid"

        # Wait for this specific process
        if wait $pid 2>/dev/null; then
            echo "PASSED: $test_name"
            PASSED_TESTS+=("$test_name")
        else
            echo "FAILED: $test_name"
            echo "Command was: $command"
            if [ -f "$output_file" ]; then
                echo "Output:"
                cat "$output_file"
            fi
            FAILED_TESTS+=("$test_name")
        fi

        # Clean up output file
        rm -f "$output_file"
        echo ""
    done
}

# Test: cvs list (list all tests)
run_test "cvs list" "$CVS list"

# Test: cvs list with statuses and filters
run_test "cvs list -o wide" "$CVS list -o wide | grep -q '^PACKAGE'"
run_test "cvs list -o json" "$CVS list -o json | python3 -c 'import json, sys; assert json.load(sys.stdin)[\"suites\"]'"
run_test "cvs list -o yaml" "$CVS list -o yaml | grep -q '^suites:'"
run_test "cvs list -l platform=mi300x" "$CVS list -l platform=mi300x | head -1 | grep -q '^PACKAGE'"
run_test "cvs list -l scheduler=baremetal -o wide" "$CVS list -l scheduler=baremetal -o wide | grep -q '^PACKAGE'"
run_test "cvs list rvs_cvs -o json" "$CVS list rvs_cvs -o json | python3 -c 'import json, sys; assert json.load(sys.stdin)[\"suites\"][0][\"tests\"]'"
run_test "cvs list -l unknown platform fails" "! $CVS list -l platform=mi999x"
run_test "cvs list -l category=inference" "$CVS list -l category=inference -o wide | grep -q vllm_single"
run_test "cvs list --show-selectors" "$CVS list --show-selectors | grep -q '^category'"

# Test: cvs list <test_name> for each test suite
echo "Testing: cvs list <test_name> for each test suite"
echo "===================="
for test in $($CVS list | grep "•" | awk '{print $2}'); do
    run_test "cvs list $test" "$CVS list $test"
done

# Test: cvs generate (list all generators)
run_test "cvs generate" "$CVS generate"

# Test: cvs generate <generator> help for each generator
echo "Testing: cvs generate <generator> help for each generator"
echo "===================="
for generator in $($CVS generate | grep -v "Available generators:" | grep -v "^$" | awk '{print $1}'); do
    run_test "cvs generate $generator -h" "$CVS generate $generator -h"
done

# Test: cvs config list / copy with a selector
run_test "cvs config list -l platform=mi300x" "$CVS config list -l platform=mi300x | grep -q '\.json'"
run_test "cvs config list -o wide" "$CVS config list -o wide | head -1 | grep -q '^CONFIG'"
run_test "cvs config list -l suite=rccl_perf -o json" "$CVS config list -l suite=rccl_perf -o json | python3 -c 'import json,sys; assert json.load(sys.stdin)[\"configs\"]'"
run_test "cvs config list -o yaml" "$CVS config list health -o yaml | grep -q '^configs:'"
run_test "cvs config list -l unknown suite fails" "! $CVS config list -l suite=no_such_suite"
run_test "cvs config list -l unknown model suggests one" "$CVS config list -l model=gpt-oss-120 2>&1 | grep -q 'did you mean gpt-oss-120b'"
run_test "cvs config list -l model=gpt-oss-120b" "$CVS config list -l model=gpt-oss-120b | grep -q '\.json'"
run_test "cvs config list --show-selectors -o json" "$CVS config list --show-selectors -o json | python3 -c 'import json,sys; assert json.load(sys.stdin)[\"selectors\"]'"
run_test "cvs config copy -l platform=mi300x" "rm -rf /tmp/cvs_cli_config_copy_\$\$ && $CVS config copy -l platform=mi300x --output /tmp/cvs_cli_config_copy_\$\$ && rm -rf /tmp/cvs_cli_config_copy_\$\$"

# Test: cvs copy-config --list
run_test "cvs copy-config --list" "$CVS copy-config --list"

# Test: cvs consolidate-report --help
run_test "cvs consolidate-report --help" "$CVS consolidate-report --help"

# Test: cvs monitor (list all monitors)
run_test "cvs monitor" "$CVS monitor"

# Test: cvs monitor <monitor> help for each monitor
echo "Testing: cvs monitor <monitor> help for each monitor"
echo "===================="
for monitor in $($CVS monitor | grep -v "Available monitors:" | grep -v "^$" | awk '{print $1}'); do
    run_test "cvs monitor $monitor -h" "$CVS monitor $monitor -h"
done

# Test: cvs exec --help
run_test "cvs exec --help" "$CVS exec --help"

# Test: cvs k8s-job help for each subcommand (a preview command, shown only with CVS_PREVIEW=1)
run_test "cvs k8s-job --help" "CVS_PREVIEW=1 $CVS k8s-job --help"
run_test "cvs k8s-job generate --help" "CVS_PREVIEW=1 $CVS k8s-job generate --help"
run_test "cvs k8s-job apply --help" "CVS_PREVIEW=1 $CVS k8s-job apply --help"
run_test "cvs k8s-job collect-results --help" "CVS_PREVIEW=1 $CVS k8s-job collect-results --help"

# Wait for all tests to complete and collect results
echo "Waiting for all tests to complete..."
echo "===================="
collect_results

# Summary
echo "===================="
echo "Test Summary:"
echo "===================="
echo "Passed: ${#PASSED_TESTS[@]}"
for test in "${PASSED_TESTS[@]}"; do
    echo "  ✓ $test"
done

if [ ${#FAILED_TESTS[@]} -gt 0 ]; then
    echo ""
    echo "Failed: ${#FAILED_TESTS[@]}"
    for test in "${FAILED_TESTS[@]}"; do
        echo "  ✗ $test"
    done
    echo ""
    echo "Some tests failed. Please check the output above for details."
    exit 1
else
    echo ""
    echo "All CVS CLI tests passed successfully!"
    echo "===================="
fi
echo ""