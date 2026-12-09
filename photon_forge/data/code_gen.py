"""Self-contained on-policy execution-verified Python trajectory generator (152 eval-disjoint specs).

Queries one or more OpenAI-compatible servers hosting the unquantized stock teacher model,
extracts the generated ```python``` block, executes the unit-test harness in a sandboxed subprocess
(timeout=2.5s), and keeps ONLY 100% syntax-valid, execution-passing, non-truncated trajectories.
Strictly eval-disjoint from `live_suite.py` (NO LRUCache, NO Dijkstra, NO MergeIntervals, NO RPN).
"""
from __future__ import annotations

import ast
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Sequence

SPECS: list[tuple[str, str, str]] = [
  [
    "LFUCache",
    "class LFUCache(capacity: int) with get(key) -> int (-1 if missing) and put(key, value) in O(1) using frequency buckets",
    "c=LFUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; assert c.get(3)==3"
  ],
  [
    "MinStack",
    "class MinStack with push(x), pop(), top(), and get_min() all in O(1)",
    "s=MinStack(); s.push(3); s.push(1); s.push(2); assert s.get_min()==1; s.pop(); s.pop(); assert s.get_min()==3"
  ],
  [
    "MaxQueue",
    "class MaxQueue with push(x), pop(), and get_max() in amortized O(1) using a monotonic deque",
    "q=MaxQueue(); q.push(2); q.push(5); q.push(3); assert q.get_max()==5; assert q.pop()==2; assert q.pop()==5; assert q.get_max()==3"
  ],
  [
    "CircularDeque",
    "class CircularDeque(k: int) with insert_front, insert_last, delete_front, delete_last, get_front, get_rear, is_empty, is_full",
    "d=CircularDeque(2); assert d.insert_last(1); assert d.insert_front(2); assert not d.insert_last(3); assert d.get_front()==2; assert d.get_rear()==1"
  ],
  [
    "PrefixTrie",
    "class PrefixTrie with insert(word: str), search(word: str) -> bool, starts_with(prefix: str) -> bool, and count_prefix(prefix: str) -> int",
    "t=PrefixTrie(); t.insert('apple'); t.insert('app'); assert t.search('app'); assert not t.search('ap'); assert t.count_prefix('ap')==2"
  ],
  [
    "UnionFind",
    "class UnionFind(n: int) with path compression + union by size, methods find(x), union(a, b) -> bool, size(x) -> int, components() -> int",
    "u=UnionFind(5); assert u.union(0,1); assert u.union(1,2); assert not u.union(0,2); assert u.size(0)==3; assert u.components()==3"
  ],
  [
    "FenwickTree",
    "class FenwickTree(n: int) with 0-indexed add(i, delta), prefix_sum(i), and range_sum(l, r) (inclusive)",
    "f=FenwickTree(5); f.add(1,4); f.add(3,7); assert f.range_sum(0,4)==11; assert f.range_sum(1,2)==4"
  ],
  [
    "SegmentTreeMax",
    "class SegmentTreeMax(nums: list[int]) with update(idx, val) and query_max(l, r) (inclusive) in O(log n)",
    "st=SegmentTreeMax([2,7,1,9,3]); assert st.query_max(0,2)==7; st.update(2,12); assert st.query_max(0,4)==12"
  ],
  [
    "SparseTableGCD",
    "class SparseTableGCD(nums: list[int]) answering O(1) query_gcd(l, r) (inclusive)",
    "st=SparseTableGCD([12,18,24,15]); assert st.query_gcd(0,2)==6; assert st.query_gcd(1,3)==3"
  ],
  [
    "BinaryHeap",
    "class BinaryHeap implementing a min-heap from scratch without heapq: push(x), pop(), peek(), __len__()",
    "h=BinaryHeap(); [h.push(x) for x in [5,1,4,2,3]]; assert [h.pop() for _ in range(5)]==[1,2,3,4,5]"
  ],
  [
    "TimeKV",
    "class TimeKV with set(key: str, val: str, ts: int) and get(key: str, ts: int) -> str returning latest value at <= ts or ''",
    "kv=TimeKV(); kv.set('a','v1',1); kv.set('a','v2',4); assert kv.get('a',3)=='v1'; assert kv.get('a',4)=='v2'; assert kv.get('a',0)==''"
  ],
  [
    "HitCounter",
    "class HitCounter(window: int = 300) with hit(ts: int) and get_hits(ts: int) -> int counting hits in (ts - window, ts]",
    "hc=HitCounter(10); hc.hit(1); hc.hit(5); hc.hit(10); assert hc.get_hits(10)==3; assert hc.get_hits(11)==2"
  ],
  [
    "RandomizedSet",
    "class RandomizedSet with O(1) insert(val) -> bool, remove(val) -> bool, and contains(val) -> bool",
    "rs=RandomizedSet(); assert rs.insert(1); assert not rs.insert(1); assert rs.insert(2); assert rs.remove(1); assert not rs.contains(1); assert rs.contains(2)"
  ],
  [
    "SnapshotArray",
    "class SnapshotArray(length: int) with set(index, val), snap() -> int, and get(index, snap_id) -> int using binary search",
    "sa=SnapshotArray(3); sa.set(0,5); s0=sa.snap(); sa.set(0,6); assert sa.get(0,s0)==5; assert sa.get(0,sa.snap())==6"
  ],
  [
    "TokenBucket",
    "class TokenBucket(rate: float, capacity: float) with allow(tokens: float, now: float) -> bool",
    "tb=TokenBucket(2.0, 4.0); assert tb.allow(3.0, 0.0); assert not tb.allow(2.0, 0.0); assert tb.allow(2.0, 0.5)"
  ],
  [
    "BloomFilter",
    "class BloomFilter(size: int, k: int) using hashlib.sha256 with add(s: str) and might_contain(s: str) -> bool",
    "bf=BloomFilter(256, 3); bf.add('alpha'); bf.add('beta'); assert bf.might_contain('alpha'); assert bf.might_contain('beta')"
  ],
  [
    "topo_sort",
    "def topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int] returning a valid topological order of 0..n-1 or [] if a cycle exists",
    "o=topo_sort(4, [(0,1),(0,2),(1,3),(2,3)]); assert len(o)==4 and o.index(0)<o.index(1)<o.index(3); assert topo_sort(2,[(0,1),(1,0)])==[]"
  ],
  [
    "kruskal_mst",
    "def kruskal_mst(n: int, edges: list[tuple[int, int, int]]) -> int returning MST total weight or -1 if disconnected",
    "assert kruskal_mst(4, [(0,1,1),(1,2,2),(0,2,5),(2,3,3)])==6; assert kruskal_mst(3, [(0,1,1)])==-1"
  ],
  [
    "bellman_ford",
    "def bellman_ford(n: int, edges: list[tuple[int, int, int]], src: int) -> list[float] | None returning shortest distances or None on reachable negative cycle",
    "assert bellman_ford(3, [(0,1,4),(0,2,5),(2,1,-3)], 0)==[0,2,5]; assert bellman_ford(2, [(0,1,1),(1,0,-2)], 0) is None"
  ],
  [
    "floyd_warshall",
    "def floyd_warshall(n: int, edges: list[tuple[int, int, int]]) -> list[list[float]] returning all-pairs shortest path matrix",
    "d=floyd_warshall(3, [(0,1,3),(1,2,4),(0,2,10)]); assert d[0][2]==7 and d[1][1]==0"
  ],
  [
    "tarjan_scc",
    "def tarjan_scc(n: int, edges: list[tuple[int, int]]) -> list[list[int]] returning strongly connected components as lists of nodes",
    "sccs=tarjan_scc(4, [(0,1),(1,2),(2,0),(2,3)]); assert sorted(sorted(c) for c in sccs)==[[0,1,2],[3]]"
  ],
  [
    "find_bridges",
    "def find_bridges(n: int, edges: list[tuple[int, int]]) -> list[tuple[int, int]] returning sorted undirected bridge edges (u<v)",
    "assert sorted(find_bridges(4, [(0,1),(1,2),(2,0),(1,3)]))==[(1,3)]"
  ],
  [
    "is_bipartite",
    "def is_bipartite(n: int, edges: list[tuple[int, int]]) -> bool checking if undirected graph is 2-colorable",
    "assert is_bipartite(4, [(0,1),(1,2),(2,3),(3,0)]); assert not is_bipartite(3, [(0,1),(1,2),(2,0)])"
  ],
  [
    "shortest_grid_bfs",
    "def shortest_grid_bfs(grid: list[list[int]]) -> int shortest 4-dir path steps from (0,0) to (r-1,c-1) avoiding 1s, or -1",
    "assert shortest_grid_bfs([[0,0,0],[1,1,0],[0,0,0]])==4; assert shortest_grid_bfs([[0,1],[1,0]])==-1"
  ],
  [
    "max_flow_ek",
    "def max_flow_ek(n: int, edges: list[tuple[int, int, int]], s: int, t: int) -> int using Edmonds-Karp",
    "assert max_flow_ek(4, [(0,1,3),(0,2,2),(1,2,5),(1,3,2),(2,3,3)], 0, 3)==5"
  ],
  [
    "bipartite_match",
    "def bipartite_match(n_left: int, n_right: int, edges: list[tuple[int, int]]) -> int maximum cardinality matching",
    "assert bipartite_match(3, 3, [(0,0),(0,1),(1,0),(2,1),(2,2)])==3"
  ],
  [
    "eulerian_path",
    "def eulerian_path(edges: list[tuple[str, str]], start: str) -> list[str] returning lexicographically smallest Eulerian path using Hierholzer's algorithm",
    "assert eulerian_path([('A','B'),('B','C'),('C','A'),('A','D')], 'A')==['A','B','C','A','D']"
  ],
  [
    "min_spanning_prim",
    "def min_spanning_prim(n: int, edges: list[tuple[int, int, int]]) -> int using Prim's algorithm with heapq, or -1 if disconnected",
    "assert min_spanning_prim(4, [(0,1,2),(0,3,6),(1,2,3),(1,3,8),(2,3,7)])==11"
  ],
  [
    "min_rooms",
    "def min_rooms(intervals: list[tuple[int, int]]) -> int minimum meeting rooms needed using a min-heap",
    "assert min_rooms([(0,30),(5,10),(15,20)])==2; assert min_rooms([(1,5),(5,10)])==1; assert min_rooms([])==0"
  ],
  [
    "insert_interval",
    "def insert_interval(intervals: list[list[int]], new_iv: list[int]) -> list[list[int]] into sorted non-overlapping intervals in O(n)",
    "assert insert_interval([[1,3],[6,9]], [2,5])==[[1,5],[6,9]]; assert insert_interval([[1,2],[3,5],[6,7],[8,10],[12,16]], [4,8])==[[1,2],[3,10],[12,16]]"
  ],
  [
    "interval_intersect",
    "def interval_intersect(a: list[list[int]], b: list[list[int]]) -> list[list[int]] returning intersections of two sorted disjoint interval lists",
    "assert interval_intersect([[0,2],[5,10]], [[1,5],[8,12]])==[[1,2],[5,5],[8,10]]"
  ],
  [
    "max_non_overlap",
    "def max_non_overlap(intervals: list[tuple[int, int]]) -> int max count of non-overlapping intervals [start, end)",
    "assert max_non_overlap([(1,3),(2,4),(3,5),(0,6)])==2"
  ],
  [
    "weighted_jobs",
    "def weighted_jobs(jobs: list[tuple[int, int, int]]) -> int max profit of non-overlapping (start, end, profit) jobs",
    "assert weighted_jobs([(1,3,50),(2,4,10),(3,5,40),(3,6,70)])==120"
  ],
  [
    "covered_length",
    "def covered_length(intervals: list[tuple[int, int]]) -> int total union length of half-open intervals [l, r)",
    "assert covered_length([(1,4),(2,6),(8,10)])==7; assert covered_length([])==0"
  ],
  [
    "eval_infix",
    "def eval_infix(expr: str) -> int evaluating +, -, *, / (trunc toward zero), unary -, and nested parens without eval()",
    "assert eval_infix('3 + 2 * (4 - 1)')==9; assert eval_infix('-(2 + 3) * 4 + 7 / 2')==-17"
  ],
  [
    "shunting_yard",
    "def shunting_yard(tokens: list[str]) -> list[str] converting infix tokens (+, -, *, /, ^ right-assoc, (, )) to postfix",
    "assert shunting_yard(['3','+','4','*','2','/','(','1','-','5',')','^','2'])==['3','4','2','*','1','5','-','2','^','/','+']"
  ],
  [
    "parse_json_mini",
    "def parse_json_mini(s: str) recursive-descent parser handling dicts, lists, strings, ints, bools, null without json module",
    "assert parse_json_mini('{\"a\": [1, true, null, \"hi\"]}')=={'a': [1, True, None, 'hi']}"
  ],
  [
    "kmp_search",
    "def kmp_search(text: str, pat: str) -> list[int] returning all starting match indices in O(n+m)",
    "assert kmp_search('ababcababa', 'aba')==[0, 5, 7]; assert kmp_search('aaaa', 'aa')==[0, 1, 2]"
  ],
  [
    "z_search",
    "def z_search(text: str, pat: str) -> list[int] using Z-algorithm in O(n+m)",
    "assert z_search('ababcababa', 'aba')==[0, 5, 7]"
  ],
  [
    "manacher",
    "def manacher(s: str) -> str returning longest palindromic substring in O(n)",
    "assert manacher('babad') in ('bab','aba'); assert manacher('cbbd')=='bb'; assert manacher('racecar')=='racecar'"
  ],
  [
    "glob_match",
    "def glob_match(s: str, p: str) -> bool matching ? (1 char) and * (0+ chars)",
    "assert glob_match('abcdef', 'a*d?f'); assert not glob_match('abcdef', 'a*e'); assert glob_match('', '***')"
  ],
  [
    "regex_match",
    "def regex_match(s: str, p: str) -> bool matching . and * (regex Kleene star) via DP",
    "assert regex_match('aab', 'c*a*b'); assert not regex_match('mississippi', 'mis*is*p*.')"
  ],
  [
    "edit_distance",
    "def edit_distance(a: str, b: str) -> int Levenshtein distance",
    "assert edit_distance('kitten', 'sitting')==3; assert edit_distance('', 'abc')==3"
  ],
  [
    "lcs_string",
    "def lcs_string(a: str, b: str) -> str returning one longest common subsequence string",
    "r=lcs_string('ABCBDAB', 'BDCABA'); assert len(r)==4"
  ],
  [
    "run_length_codec",
    "def rle_encode(s: str) -> list[tuple[str, int]] and def rle_decode(pairs: list[tuple[str, int]]) -> str",
    "assert rle_encode('aaabbc')==[('a',3),('b',2),('c',1)]; assert rle_decode(rle_encode('aaabbc'))=='aaabbc'"
  ],
  [
    "varint_codec",
    "def encode_varint(n: int) -> bytes and def decode_varint(data: bytes) -> tuple[int, int] (value, bytes_read) for unsigned LEB128",
    "for x in [0,1,127,128,300,16384,999999]: b=encode_varint(x); assert decode_varint(b)==(x, len(b))"
  ],
  [
    "compare_semver",
    "def compare_semver(a: str, b: str) -> int returning -1, 0, or 1 supporting major.minor.patch and optional -prerelease",
    "assert compare_semver('1.0.0-alpha', '1.0.0')==-1; assert compare_semver('1.2.10', '1.2.2')==1; assert compare_semver('2.0.0','2.0.0')==0"
  ],
  [
    "balanced_brackets",
    "def balanced_brackets(s: str) -> bool checking (), [], {} ignoring non-bracket chars",
    "assert balanced_brackets('a(b[c{d}])'); assert not balanced_brackets('([)]')"
  ],
  [
    "csv_parse_line",
    "def csv_parse_line(line: str) -> list[str] handling quoted fields and escaped doubled quotes \"\" without csv module",
    "assert csv_parse_line('a,\"b,c\",\"d\"\"e\",f')==['a','b,c','d\"e','f']"
  ],
  [
    "lis_length",
    "def lis_length(nums: list[int]) -> int O(n log n) longest strictly increasing subsequence length",
    "assert lis_length([10,9,2,5,3,7,101,18])==4; assert lis_length([])==0"
  ],
  [
    "knapsack_01",
    "def knapsack_01(weights: list[int], values: list[int], cap: int) -> int",
    "assert knapsack_01([2,3,4,5], [3,4,5,6], 5)==7"
  ],
  [
    "coin_change_min",
    "def coin_change_min(coins: list[int], amount: int) -> int returning min coins or -1",
    "assert coin_change_min([1,2,5], 11)==3; assert coin_change_min([2], 3)==-1; assert coin_change_min([1], 0)==0"
  ],
  [
    "word_break",
    "def word_break(s: str, word_dict: list[str]) -> bool",
    "assert word_break('leetcode', ['leet','code']); assert not word_break('catsandog', ['cats','dog','sand','and','cat'])"
  ],
  [
    "max_subarray",
    "def max_subarray(nums: list[int]) -> int Kadane's algorithm handling all-negative arrays",
    "assert max_subarray([-2,1,-3,4,-1,2,1,-5,4])==6; assert max_subarray([-5,-2,-8])==-2"
  ],
  [
    "merge_sort_inv",
    "def count_inversions(nums: list[int]) -> int in O(n log n) via merge sort",
    "assert count_inversions([2,4,1,3,5])==3; assert count_inversions([5,4,3,2,1])==10"
  ],
  [
    "quickselect",
    "def kth_smallest(nums: list[int], k: int) -> int (1-indexed k) without sorting the whole array",
    "assert kth_smallest([7,10,4,3,20,15], 3)==7; assert kth_smallest([5,5,5], 2)==5"
  ],
  [
    "search_rotated",
    "def search_rotated(nums: list[int], target: int) -> int in O(log n) for rotated sorted distinct array, or -1",
    "assert search_rotated([4,5,6,7,0,1,2], 0)==4; assert search_rotated([4,5,6,7,0,1,2], 3)==-1"
  ],
  [
    "median_two_sorted",
    "def median_two_sorted(a: list[int], b: list[int]) -> float in O(log(min(m,n)))",
    "assert median_two_sorted([1,3], [2])==2.0; assert median_two_sorted([1,2], [3,4])==2.5"
  ],
  [
    "trapping_rain",
    "def trap_rain(height: list[int]) -> int in O(n) time O(1) space",
    "assert trap_rain([0,1,0,2,1,0,1,3,2,1,2,1])==6; assert trap_rain([4,2,0,3,2,5])==9"
  ],
  [
    "largest_rect_hist",
    "def largest_rect(heights: list[int]) -> int in O(n) using monotonic stack",
    "assert largest_rect([2,1,5,6,2,3])==10; assert largest_rect([2,4])==4"
  ],
  [
    "sliding_window_max",
    "def sliding_window_max(nums: list[int], k: int) -> list[int] in O(n) using deque",
    "assert sliding_window_max([1,3,-1,-3,5,3,6,7], 3)==[3,3,5,5,6,7]"
  ],
  [
    "n_queens_count",
    "def n_queens_count(n: int) -> int using bitmask backtracking",
    "assert n_queens_count(4)==2; assert n_queens_count(8)==92"
  ],
  [
    "sieve_primes",
    "def sieve_primes(n: int) -> list[int] all primes <= n",
    "assert sieve_primes(20)==[2,3,5,7,11,13,17,19]; assert sieve_primes(1)==[]"
  ],
  [
    "mod_inverse",
    "def mod_inverse(a: int, m: int) -> int | None using extended Euclidean algorithm (None if gcd != 1)",
    "assert mod_inverse(3, 11)==4; assert mod_inverse(6, 9) is None"
  ],
  [
    "matrix_pow",
    "def fib_fast(n: int, mod: int = 10**9+7) -> int in O(log n) using 2x2 matrix exponentiation",
    "assert fib_fast(0)==0; assert fib_fast(10)==55; assert fib_fast(50)==12586269025 % (10**9+7)"
  ],
  [
    "convex_hull",
    "def convex_hull(points: list[tuple[int, int]]) -> list[tuple[int, int]] returning CCW hull vertices using Andrew's monotone chain",
    "h=convex_hull([(0,0),(2,0),(2,2),(0,2),(1,1)]); assert len(h)==4 and (1,1) not in h"
  ],
  [
    "huffman_len",
    "def huffman_total_bits(freqs: list[int]) -> int computing optimal Huffman weighted path length (single symbol costs freq)",
    "assert huffman_total_bits([5,9,12,13,16,45])==224; assert huffman_total_bits([10])==10"
  ],
  [
    "spiral_matrix",
    "def spiral_order(mat: list[list[int]]) -> list[int]",
    "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5]"
  ],
  [
    "rotate_matrix",
    "def rotate_90_cw(mat: list[list[int]]) -> list[list[int]] returning a new 90-degree clockwise rotated matrix",
    "assert rotate_90_cw([[1,2],[3,4]])==[[3,1],[4,2]]"
  ],
  [
    "group_anagrams",
    "def group_anagrams(words: list[str]) -> list[list[str]]",
    "g=group_anagrams(['eat','tea','tan','ate','nat','bat']); assert sorted(sorted(x) for x in g)==[['ate','eat','tea'],['bat'],['nat','tan']]"
  ],
  [
    "subarray_sum_k",
    "def subarray_sum_k(nums: list[int], k: int) -> int count of contiguous subarrays summing to k in O(n)",
    "assert subarray_sum_k([1,1,1], 2)==2; assert subarray_sum_k([1,2,3,-3,1,2], 3)==6"
  ],
  [
    "min_window_sub",
    "def min_window_sub(s: str, t: str) -> str minimum window in s containing all chars of t (with multiplicity)",
    "assert min_window_sub('ADOBECODEBANC', 'ABC')=='BANC'; assert min_window_sub('a', 'aa')==''"
  ],
  [
    "spfa_shortest",
    "def spfa_shortest(n: int, edges: list[tuple[int, int, int]], src: int) -> list[float] | None using SPFA on directed weighted graph (returns None on reachable negative cycle, float('inf') if unreachable)",
    "assert spfa_shortest(4, [(0,1,2),(1,2,3),(0,2,10),(2,3,1)], 0)==[0,2,5,6]; assert spfa_shortest(3, [(0,1,1),(1,2,-3),(2,1,1)], 0) is None"
  ],
  [
    "dag_longest_path",
    "def dag_longest_path(n: int, edges: list[tuple[int, int, int]], src: int) -> list[float] returning longest weighted path from src in a DAG (-inf if unreachable)",
    "r=dag_longest_path(4, [(0,1,2),(0,2,4),(1,2,3),(2,3,5)], 0); assert r==[0,2,5,10]"
  ],
  [
    "dag_shortest_path",
    "def dag_shortest_path(n: int, edges: list[tuple[int, int, int]], src: int) -> list[float] returning shortest weighted path in a DAG using topological order (inf if unreachable)",
    "r=dag_shortest_path(4, [(0,1,2),(0,2,6),(1,2,3),(2,3,-1)], 0); assert r==[0,2,5,4]"
  ],
  [
    "zero_one_bfs",
    "def zero_one_bfs(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int] using a deque for undirected graph with edge weights in {0, 1} (-1 if unreachable)",
    "assert zero_one_bfs(5, [(0,1,0),(1,2,1),(0,3,1),(3,2,0),(2,4,0)], 0)==[0,0,1,1,1]"
  ],
  [
    "k_stops_cheapest",
    "def cheapest_within_k_stops(n: int, flights: list[tuple[int, int, int]], src: int, dst: int, k: int) -> int returning min cost with at most k intermediate stops (-1 if impossible)",
    "assert cheapest_within_k_stops(4, [(0,1,100),(1,2,100),(2,0,100),(1,3,600),(2,3,200)], 0, 3, 1)==700; assert cheapest_within_k_stops(4, [(0,1,100),(1,2,100),(2,3,200)], 0, 3, 2)==400"
  ],
  [
    "min_bottleneck_path",
    "def min_bottleneck_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int returning minimum possible maximum edge weight on an undirected path from src to dst (-1 if disconnected)",
    "assert min_bottleneck_path(4, [(0,1,5),(1,3,4),(0,2,2),(2,3,3)], 0, 3)==3; assert min_bottleneck_path(3, [(0,1,2)], 0, 2)==-1"
  ],
  [
    "max_prob_path",
    "def max_prob_path(n: int, edges: list[tuple[int, int, float]], src: int, dst: int) -> float returning max product probability path in undirected graph (0.0 if unreachable)",
    "assert abs(max_prob_path(3, [(0,1,0.5),(1,2,0.5),(0,2,0.2)], 0, 2) - 0.25) < 1e-6"
  ],
  [
    "shortest_cycle_undirected",
    "def shortest_cycle(n: int, edges: list[tuple[int, int]]) -> int returning length of shortest simple cycle in undirected graph (-1 if acyclic)",
    "assert shortest_cycle(5, [(0,1),(1,2),(2,0),(2,3),(3,4),(4,2)])==3; assert shortest_cycle(4, [(0,1),(1,2),(2,3)])==-1"
  ],
  [
    "tree_diameter",
    "def tree_diameter(n: int, edges: list[tuple[int, int]]) -> int returning diameter (edge count) of an undirected tree",
    "assert tree_diameter(6, [(0,1),(1,2),(2,3),(1,4),(4,5)])==4; assert tree_diameter(1, [])==0"
  ],
  [
    "tree_centroids",
    "def tree_centroids(n: int, edges: list[tuple[int, int]]) -> list[int] returning sorted list of all centroids (removing centroid leaves all components <= n//2)",
    "assert tree_centroids(4, [(0,1),(1,2),(2,3)])==[1,2]; assert tree_centroids(5, [(0,1),(0,2),(0,3),(0,4)])==[0]"
  ],
  [
    "TreeLCA",
    "class TreeLCA(n: int, edges: list[tuple[int, int]], root: int = 0) with binary lifting methods lca(u, v) -> int and dist(u, v) -> int",
    "t=TreeLCA(6, [(0,1),(0,2),(1,3),(1,4),(2,5)]); assert t.lca(3,4)==1; assert t.lca(3,5)==0; assert t.dist(3,5)==4"
  ],
  [
    "articulation_points",
    "def articulation_points(n: int, edges: list[tuple[int, int]]) -> list[int] returning sorted cut vertices of an undirected graph using Tarjan algorithm",
    "assert articulation_points(5, [(0,1),(1,2),(2,0),(1,3),(3,4)])==[1,3]"
  ],
  [
    "count_shortest_paths",
    "def count_shortest_paths(n: int, edges: list[tuple[int, int]], src: int, dst: int) -> int returning number of shortest unweighted paths from src to dst in undirected graph",
    "assert count_shortest_paths(5, [(0,1),(0,2),(1,3),(2,3),(3,4),(0,3)], 0, 4)==1; assert count_shortest_paths(4, [(0,1),(0,2),(1,3),(2,3)], 0, 3)==2"
  ],
  [
    "multi_source_grid",
    "def nearest_zero_dist(grid: list[list[int]]) -> list[list[int]] returning Manhattan distance to nearest 0 cell via multi-source BFS",
    "assert nearest_zero_dist([[0,0,0],[0,1,0],[1,1,1]])==[[0,0,0],[0,1,0],[1,2,1]]"
  ],
  [
    "islands_count",
    "def count_islands(grid: list[list[int]]) -> int counting 4-connected components of 1s",
    "assert count_islands([[1,1,0,0],[1,0,0,1],[0,0,1,1]])==2; assert count_islands([[0,0],[0,0]])==0"
  ],
  [
    "eval_prefix",
    "def eval_prefix(tokens: list[str]) -> int evaluating Polish prefix notation (+, -, *, / truncating toward zero)",
    "assert eval_prefix(['+','*','2','3','4'])==10; assert eval_prefix(['/','-7','2'])==-3; assert eval_prefix(['-','10','+','3','2'])==5"
  ],
  [
    "eval_bool_expr",
    "def eval_bool_expr(expr: str) -> bool evaluating 't', 'f', '!(e)', '&(e1,e2,...)', '|(e1,e2,...)'",
    "assert eval_bool_expr('|(&(t,f,t),!(f))') is True; assert eval_bool_expr('&(|(f),t)') is False"
  ],
  [
    "decode_nested_str",
    "def decode_string(s: str) -> str decoding k[encoded] nested repeat strings",
    "assert decode_string('3[a2[c]]')=='accaccacc'; assert decode_string('2[abc]3[cd]ef')=='abcabccdcdcdef'"
  ],
  [
    "simplify_unix_path",
    "def simplify_path(path: str) -> str canonicalizing a POSIX absolute path",
    "assert simplify_path('/a/./b/../../c/')=='/c'; assert simplify_path('/../')=='/'; assert simplify_path('/home//foo/')=='/home/foo'"
  ],
  [
    "asteroid_collision",
    "def asteroid_collision(asteroids: list[int]) -> list[int] simulating signed moving asteroids with a stack",
    "assert asteroid_collision([5,10,-5])==[5,10]; assert asteroid_collision([8,-8])==[]; assert asteroid_collision([10,2,-5])==[10]"
  ],
  [
    "daily_temperatures",
    "def daily_temperatures(temps: list[int]) -> list[int] returning days until a warmer temperature via monotonic stack",
    "assert daily_temperatures([73,74,75,71,69,72,76,73])==[1,1,4,2,1,1,0,0]"
  ],
  [
    "next_greater_circular",
    "def next_greater_circular(nums: list[int]) -> list[int] returning next greater element in circular array (-1 if none)",
    "assert next_greater_circular([1,2,1])==[2,-1,2]; assert next_greater_circular([5,4,3,2,1])==[-1,5,5,5,5]"
  ],
  [
    "mini_lisp_eval",
    "def eval_sexpr(s: str) -> int evaluating nested integer S-expressions with +, -, *, //",
    "assert eval_sexpr('(+ 1 (* 2 (- 5 3)))')==5; assert eval_sexpr('(+ 1 2 3 4)')==10"
  ],
  [
    "parse_ini",
    "def parse_ini(text: str) -> dict[str, dict[str, str]] parsing [section] headers, key=value pairs, trimming spaces and skipping #/; comments and blank lines",
    "r=parse_ini('# c\\n[db]\\nhost = localhost\\nport=5432\\n\\n[app]\\ndebug=true'); assert r=={'db':{'host':'localhost','port':'5432'},'app':{'debug':'true'}}"
  ],
  [
    "parse_query_string",
    "def parse_query(qs: str) -> dict[str, list[str]] parsing URL query strings with %XX hex decoding and + as space without urllib",
    "assert parse_query('a=1&b=hello+world&a=2%203')=={'a':['1','2 3'],'b':['hello world']}"
  ],
  [
    "parse_semver_range",
    "def matches_semver(ver: str, spec: str) -> bool checking space-separated constraints (>=, <=, >, <, ==) on major.minor.patch",
    "assert matches_semver('1.4.2', '>=1.2.0 <2.0.0'); assert not matches_semver('2.0.0', '>=1.2.0 <2.0.0'); assert matches_semver('1.2.0', '==1.2.0')"
  ],
  [
    "NestedIter",
    "class NestedIter(nested: list) lazily iterating integers in arbitrarily nested lists with has_next() -> bool and next() -> int",
    "it=NestedIter([[1,1],2,[1,[3,4]]]); out=[]\nwhile it.has_next(): out.append(it.next())\nassert out==[1,1,2,1,3,4]"
  ],
  [
    "xml_tag_validator",
    "def validate_tags(s: str) -> bool checking well-formed <tag>...</tag> and self-closing <tag/> tags (alphanumeric tag names)",
    "assert validate_tags('<a><b>hi</b><c/></a>'); assert not validate_tags('<a><b></a></b>'); assert not validate_tags('<a>')"
  ],
  [
    "mini_stack_vm",
    "def run_vm(prog: list[str]) -> list[int] executing stack bytecode instructions: PUSH n, ADD, SUB, MUL, DUP, SWAP, POP, JZ idx, JMP idx, HALT",
    "assert run_vm(['PUSH 3','PUSH 4','ADD','DUP','MUL'])==[49]; assert run_vm(['PUSH 5','PUSH 2','SWAP','SUB'])==[-3]"
  ],
  [
    "infix_to_ast",
    "def parse_infix_ast(expr: str) building binary AST tuples (op, left, right) and ints for +, -, *, / and parentheses with standard precedence",
    "assert parse_infix_ast('1 + 2 * (3 + 4)')==('+', 1, ('*', 2, ('+', 3, 4)))"
  ],
  [
    "FIFOCache",
    "class FIFOCache(capacity: int) with O(1) get(key) -> int (-1 if missing) and put(key, val) evicting oldest inserted key",
    "c=FIFOCache(2); c.put(1,10); c.put(2,20); assert c.get(1)==10; c.put(3,30); assert c.get(1)==-1; assert c.get(2)==20; assert c.get(3)==30"
  ],
  [
    "TTLCache",
    "class TTLCache with put(key, val, ttl, now) and get(key, now) -> int (-1 if missing or expired where expiry is now >= stored_at + ttl)",
    "c=TTLCache(); c.put('k',42,10,100); assert c.get('k',109)==42; assert c.get('k',110)==-1"
  ],
  [
    "MRUCache",
    "class MRUCache(capacity: int) with O(1) get(key) -> int (-1 if missing) and put(key, val) evicting the MOST recently used key when full",
    "c=MRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(1)==-1; assert c.get(2)==2; assert c.get(3)==3"
  ],
  [
    "RingBuffer",
    "class RingBuffer(cap: int) overwrite-oldest fixed ring buffer with push(x), pop() -> int | None, to_list() -> list[int], __len__()",
    "r=RingBuffer(3); [r.push(x) for x in [1,2,3,4]]; assert r.to_list()==[2,3,4]; assert r.pop()==2; assert len(r)==2"
  ],
  [
    "DoublyLinkedList",
    "class DoublyLinkedList with push_front(x), push_back(x), pop_front(), pop_back(), remove_first(x) -> bool, to_list() -> list",
    "dl=DoublyLinkedList(); dl.push_back(1); dl.push_back(2); dl.push_front(0); assert dl.remove_first(1); assert dl.to_list()==[0,2]; assert dl.pop_back()==2"
  ],
  [
    "SortedSet",
    "class SortedSet using bisect with add(x), remove(x), contains(x), floor(x) (largest <= x or None), ceil(x) (smallest >= x or None), rank(x) (count < x)",
    "s=SortedSet(); [s.add(x) for x in [5,1,9,3]]; assert s.floor(4)==3; assert s.ceil(4)==5; assert s.rank(5)==2; s.remove(3); assert not s.contains(3)"
  ],
  [
    "SlidingWindowLimiter",
    "class SlidingWindowLimiter(limit: int, window: float) with allow(user: str, now: float) -> bool allowing at most limit calls in (now - window, now]",
    "rl=SlidingWindowLimiter(2, 10.0); assert rl.allow('u',1.0); assert rl.allow('u',5.0); assert not rl.allow('u',9.0); assert rl.allow('u',11.5)"
  ],
  [
    "LeakyBucket",
    "class LeakyBucket(capacity: float, leak_rate: float) with allow(amount: float, now: float) -> bool",
    "lb=LeakyBucket(5.0, 1.0); assert lb.allow(4.0, 0.0); assert not lb.allow(2.0, 0.0); assert lb.allow(2.0, 1.5)"
  ],
  [
    "TrieWithDelete",
    "class TrieWithDelete with insert(w), delete(w) -> bool, count_words(w) -> int, count_prefix(p) -> int",
    "t=TrieWithDelete(); t.insert('cat'); t.insert('cat'); t.insert('car'); assert t.count_prefix('ca')==3; assert t.delete('cat'); assert t.count_words('cat')==1; assert t.count_prefix('ca')==2"
  ],
  [
    "IntervalMap",
    "class IntervalMap supporting assign(l: int, r: int, val) on half-open [l, r) overwriting prior values, and get(x: int) returning val or None",
    "m=IntervalMap(); m.assign(1,5,'a'); m.assign(3,7,'b'); assert m.get(2)=='a'; assert m.get(3)=='b'; assert m.get(6)=='b'; assert m.get(7) is None"
  ],
  [
    "DisjointRanges",
    "class DisjointRanges with add_num(val: int) and get_intervals() -> list[list[int]] returning sorted disjoint inclusive ranges",
    "dr=DisjointRanges(); [dr.add_num(x) for x in [1,3,7,2,6]]; assert dr.get_intervals()==[[1,3],[6,7]]"
  ],
  [
    "MedianFinder",
    "class MedianFinder with O(log n) add(x: int) and O(1) median() -> float using two heaps",
    "mf=MedianFinder(); [mf.add(x) for x in [5,2,8]]; assert mf.median()==5.0; mf.add(10); assert mf.median()==6.5"
  ],
  [
    "TopKTracker",
    "class TopKTracker(k: int) maintaining top-k largest values using a min-heap with add(x: int) and top_k() -> list[int] sorted descending",
    "tk=TopKTracker(3); [tk.add(x) for x in [4,1,9,2,7,5]]; assert tk.top_k()==[9,7,5]"
  ],
  [
    "BrowserHistory",
    "class BrowserHistory(homepage: str) with visit(url), back(steps) -> str, forward(steps) -> str",
    "bh=BrowserHistory('a'); bh.visit('b'); bh.visit('c'); assert bh.back(1)=='b'; assert bh.forward(1)=='c'; bh.visit('d'); assert bh.forward(2)=='d'; assert bh.back(2)=='b'"
  ],
  [
    "UndoRedoText",
    "class UndoRedoText with insert(s: str), delete(k: int) (last k chars), undo(), redo(), text() -> str",
    "ed=UndoRedoText(); ed.insert('hello'); ed.insert(' world'); ed.delete(6); assert ed.text()=='hello'; ed.undo(); assert ed.text()=='hello world'; ed.redo(); assert ed.text()=='hello'"
  ],
  [
    "erase_overlap_min",
    "def erase_overlap_intervals(intervals: list[list[int]]) -> int minimum number of half-open intervals to remove so none overlap",
    "assert erase_overlap_intervals([[1,2],[2,3],[3,4],[1,3]])==1; assert erase_overlap_intervals([[1,2],[1,2],[1,2]])==2"
  ],
  [
    "interval_cover_min",
    "def min_intervals_to_cover(intervals: list[tuple[int, int]], target: int) -> int minimum intervals needed to cover [0, target] (-1 if impossible)",
    "assert min_intervals_to_cover([(0,2),(1,5),(4,8),(6,10)], 10)==3; assert min_intervals_to_cover([(0,2),(4,6)], 6)==-1"
  ],
  [
    "employee_free_time",
    "def common_free_time(schedules: list[list[tuple[int, int]]]) -> list[tuple[int, int]] returning finite non-empty common free intervals between busy times",
    "assert common_free_time([[(1,2),(5,6)],[(1,3)],[(4,10)]])==[(3,4)]"
  ],
  [
    "skyline_outline",
    "def get_skyline(buildings: list[tuple[int, int, int]]) -> list[tuple[int, int]] returning skyline keypoints for (left, right, height)",
    "assert get_skyline([(2,9,10),(3,7,15),(5,12,12)])==[(2,10),(3,15),(7,12),(12,0)]"
  ],
  [
    "car_pooling",
    "def car_pooling(trips: list[tuple[int, int, int]], capacity: int) -> bool for (passengers, start, end) trips using difference array",
    "assert not car_pooling([(2,1,5),(3,3,7)], 4); assert car_pooling([(2,1,5),(3,3,7)], 5)"
  ],
  [
    "task_scheduler",
    "def least_interval(tasks: list[str], cooldown: int) -> int minimum time units to finish all tasks with same-task cooldown",
    "assert least_interval(['A','A','A','B','B','B'], 2)==8; assert least_interval(['A','A','A','B','B','B'], 0)==6"
  ],
  [
    "course_schedule_max",
    "def max_courses(courses: list[tuple[int, int]]) -> int max courses (duration, last_day) completable via greedy max-heap",
    "assert max_courses([(100,200),(200,1300),(1000,1250),(2000,3200)])==3"
  ],
  [
    "gas_station_circuit",
    "def can_complete_circuit(gas: list[int], cost: list[int]) -> int returning unique valid starting index or -1 in O(n)",
    "assert can_complete_circuit([1,2,3,4,5], [3,4,5,1,2])==3; assert can_complete_circuit([2,3,4], [3,4,3])==-1"
  ],
  [
    "jump_game_min",
    "def min_jumps(nums: list[int]) -> int minimum jumps from index 0 to n-1 in O(n) greedy",
    "assert min_jumps([2,3,1,1,4])==2; assert min_jumps([2,3,0,1,4])==2; assert min_jumps([0])==0"
  ],
  [
    "partition_labels",
    "def partition_labels(s: str) -> list[int] returning sizes of maximal partitions where each letter appears in at most one part",
    "assert partition_labels('ababcbacadefegdehijhklij')==[9,7,8]"
  ],
  [
    "catalan_mod",
    "def catalan_mod(n: int, mod: int = 10**9+7) -> int computing the nth Catalan number modulo prime mod",
    "assert [catalan_mod(i) for i in range(6)]==[1,1,2,5,14,42]"
  ],
  [
    "CombMod",
    "class CombMod(max_n: int, mod: int = 10**9+7) with precomputed factorials and ncr(n, r) -> int, npr(n, r) -> int",
    "cm=CombMod(20); assert cm.ncr(10,3)==120; assert cm.npr(5,2)==20; assert cm.ncr(5,6)==0"
  ],
  [
    "derangements_mod",
    "def derangements_mod(n: int, mod: int = 10**9+7) -> int computing subfactorial !n modulo mod",
    "assert [derangements_mod(i) for i in range(6)]==[1,0,1,2,9,44]"
  ],
  [
    "stirling_second",
    "def stirling_second(n: int, k: int, mod: int = 10**9+7) -> int computing Stirling number of the second kind S(n, k) % mod",
    "assert stirling_second(4,2)==7; assert stirling_second(5,3)==25; assert stirling_second(0,0)==1"
  ],
  [
    "partition_count",
    "def partition_count(n: int) -> int returning number of integer partitions p(n) via DP",
    "assert [partition_count(i) for i in range(7)]==[1,1,2,3,5,7,11]"
  ],
  [
    "matrix_chain_min",
    "def matrix_chain_min(dims: list[int]) -> int minimum scalar multiplications for matrices with dimensions dims[i] x dims[i+1]",
    "assert matrix_chain_min([10,30,5,60])==4500; assert matrix_chain_min([40,20,30,10,30])==26000"
  ],
  [
    "burst_balloons",
    "def burst_balloons(nums: list[int]) -> int maximum coins from bursting balloons using interval DP",
    "assert burst_balloons([3,1,5,8])==167; assert burst_balloons([1,5])==10"
  ],
  [
    "pal_partition_min",
    "def min_palindrome_cuts(s: str) -> int minimum cuts to partition s into palindromic substrings",
    "assert min_palindrome_cuts('aab')==1; assert min_palindrome_cuts('racecar')==0; assert min_palindrome_cuts('abac')==1"
  ],
  [
    "distinct_subseq",
    "def num_distinct_subseq(s: str, t: str) -> int counting distinct subsequences of s equal to t",
    "assert num_distinct_subseq('rabbbit', 'rabbit')==3; assert num_distinct_subseq('babgbag', 'bag')==5"
  ],
  [
    "interleave_string",
    "def is_interleave(s1: str, s2: str, s3: str) -> bool via O(len(s2)) DP",
    "assert is_interleave('aabcc', 'dbbca', 'aadbbcbcac'); assert not is_interleave('aabcc', 'dbbca', 'aadbbbaccc')"
  ],
  [
    "house_robber_circle",
    "def rob_circle(nums: list[int]) -> int max non-adjacent sum in a circular array",
    "assert rob_circle([2,3,2])==3; assert rob_circle([1,2,3,1])==4; assert rob_circle([7])==7"
  ],
  [
    "max_product_subarray",
    "def max_product_subarray(nums: list[int]) -> int handling negatives and zeros in O(n)",
    "assert max_product_subarray([2,3,-2,4])==6; assert max_product_subarray([-2,0,-1])==0; assert max_product_subarray([-2,3,-4])==24"
  ],
  [
    "longest_common_sub",
    "def longest_common_substring(a: str, b: str) -> str returning one longest contiguous common substring",
    "assert longest_common_substring('abcdefg', 'zbcdeyx')=='bcde'; assert longest_common_substring('abc', 'xyz')==''"
  ],
  [
    "rabin_karp_search",
    "def rabin_karp(text: str, pat: str) -> list[int] returning all starting match indices using rolling polynomial hash with exact verification",
    "assert rabin_karp('ababa', 'aba')==[0,2]; assert rabin_karp('aaaaa', 'aa')==[0,1,2,3]"
  ],
  [
    "suffix_array_lcp",
    "def suffix_array_lcp(s: str) -> tuple[list[int], list[int]] returning suffix array and Kasai LCP array (len n-1)",
    "sa, lcp = suffix_array_lcp('banana'); assert sa==[5,3,1,0,4,2]; assert lcp==[1,3,0,0,2]"
  ],
  [
    "tree_codec",
    "def serialize_tree(root) -> str and def deserialize_tree(data: str) where tree nodes are None or (val, left, right) tuples",
    "t=(1,(2,None,None),(3,(4,None,None),(5,None,None))); assert deserialize_tree(serialize_tree(t))==t; assert deserialize_tree(serialize_tree(None)) is None"
  ],
  [
    "roman_codec",
    "def int_to_roman(n: int) -> str and def roman_to_int(s: str) -> int for 1..3999",
    "assert int_to_roman(1994)=='MCMXCIV'; assert roman_to_int('MCMXCIV')==1994; assert all(roman_to_int(int_to_roman(x))==x for x in [1,4,9,42,99,400,999,3999])"
  ],
  [
    "base62_codec",
    "def encode_base62(n: int) -> str and def decode_base62(s: str) -> int using alphabet 0-9A-Za-z for n >= 0",
    "assert encode_base62(0)=='0'; assert all(decode_base62(encode_base62(x))==x for x in [0,1,61,62,123456789])"
  ],
  [
    "huffman_codec",
    "def huffman_encode(s: str) -> tuple[str, dict[str, str]] and def huffman_decode(bits: str, codes: dict[str, str]) -> str",
    "for st in ['abracadabra', 'aaaa', 'hello world!']:\n  b, c = huffman_encode(st); assert huffman_decode(b, c)==st"
  ],
  [
    "mat_det_mod",
    "def det_mod(mat: list[list[int]], p: int) -> int computing determinant modulo prime p via Gaussian elimination",
    "assert det_mod([[1,2],[3,4]], 1000000007)==(1000000007-2); assert det_mod([[6,1,1],[4,-2,5],[2,8,7]], 1000000007)==(1000000007-306)"
  ],
  [
    "crt_solve",
    "def crt_solve(rems: list[int], mods: list[int]) -> tuple[int, int] solving pairwise-coprime Chinese Remainder Theorem returning (x % M, M)",
    "assert crt_solve([2,3,2], [3,5,7])==(23, 105); assert crt_solve([1,4,6], [3,5,7])==(34, 105)"
  ],
  [
    "prime_factors",
    "def prime_factors(n: int) -> list[int] returning sorted prime factors with multiplicity for n >= 1",
    "assert prime_factors(1)==[]; assert prime_factors(360)==[2,2,2,3,3,5]; assert prime_factors(999983)==[999983]"
  ],
  [
    "rat_arith",
    "def rat_add(a: tuple[int,int], b: tuple[int,int]) -> tuple[int,int] and def rat_mul(a: tuple[int,int], b: tuple[int,int]) -> tuple[int,int] returning reduced fractions with positive denominator",
    "assert rat_add((1,6),(1,3))==(1,2); assert rat_add((-1,2),(1,2))==(0,1); assert rat_mul((2,-3),(9,4))==(-3,2)"
  ],
  [
    "poly_ops",
    "def poly_eval(c: list[int], x: int) -> int (c[i] is coeff of x^i), def poly_mul(a: list[int], b: list[int]) -> list[int], def poly_deriv(c: list[int]) -> list[int]",
    "assert poly_eval([1,2,3], 2)==17; assert poly_mul([1,1],[1,-1])==[1,0,-1]; assert poly_deriv([5,3,2,1])==[3,4,3]"
  ],
  [
    "sparse_matmul",
    "def sparse_matmul(a: list[list[int]], b: list[list[int]]) -> list[list[int]] multiplying sparse integer matrices efficiently",
    "assert sparse_matmul([[1,0,0],[-1,0,3]], [[7,0,0],[0,0,0],[0,0,1]])==[[7,0,0],[-7,0,3]]"
  ]
]

TEMPLATES: list[str] = [
    "Write concise, bug-free Python code to implement {spec}. Keep your thinking brief and direct, include all required imports, and output ONLY a single ```python``` code block.",
    "Implement in clean, self-contained Python (stdlib imports only): {spec}. Think concisely (a few sentences) and emit the complete implementation inside one ```python``` block.",
    "In Python 3, implement {spec}. Handle edge cases cleanly, keep reasoning short, include all imports, and put your solution in a single ```python``` fence.",
    "Provide a concise, verified Python implementation for {spec} (with all necessary imports). Avoid lengthy reasoning and output the final code in one ```python``` block.",
    "Implement {spec} cleanly in standard Python 3. Keep explanation minimal and return only the working code in a single ```python``` code block.",
]


def extract_python(content: str) -> str | None:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", content, re.DOTALL)
    if m:
        return m[-1].strip()
    if "def " in content or "class " in content:
        return content.strip()
    return None


def verify_code(code: str, test_harness: str, timeout_s: float = 2.5) -> bool:
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    full = code + "\n\n" + test_harness + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as tf:
        tf.write(full)
        tf.flush()
        try:
            r = subprocess.run([sys.executable, tf.name], capture_output=True, timeout=timeout_s)
            return r.returncode == 0
        except Exception:
            return False


def run_code_generation(
    urls: Sequence[str],
    model: str,
    out_path: str | Path,
    workers: int = 24,
    max_tokens: int = 1600,
    max_keep_tokens: int = 1300,
    seed: int = 20261209,
    temperature: float = 0.35,
    specs: Sequence[tuple[str, str, str]] = SPECS,
) -> dict[str, int]:
    """Generate and sandbox-verify on-policy Python coding trajectories into a JSONL file."""
    clean_urls = [u.strip().rstrip("/") for u in urls if u.strip()]
    items = []
    for name, spec, harness in specs:
        for t_idx, tmpl in enumerate(TEMPLATES):
            items.append({
                "id": f"code_{name}_{t_idx}",
                "cat": "verified_code",
                "prompt": tmpl.format(spec=spec),
                "harness": harness,
            })
    rng = random.Random(seed)
    rng.shuffle(items)

    lock = threading.Lock()
    done = kept = skipped_len = tot_comp = 0
    t0 = time.perf_counter()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fout = open(out_path, "w")

    def worker(idx_it: tuple[int, dict[str, str]]) -> None:
        nonlocal done, kept, skipped_len, tot_comp
        idx, it = idx_it
        url = clean_urls[idx % len(clean_urls)]
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": it["prompt"]}],
            "temperature": 0.0 if (idx % 4 == 0) else temperature,
            "top_p": 0.95,
            "max_tokens": max_tokens,
        }).encode()
        req = urllib.request.Request(f"{url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read())
            ch = data["choices"][0]
            msg = ch["message"]
            u = data["usage"]
            content = msg.get("content") or ""
            ct = int(u["completion_tokens"])
            ok = False
            too_long = False
            if ch.get("finish_reason") == "stop" and content.strip():
                if ct > max_keep_tokens:
                    too_long = True
                else:
                    code = extract_python(content)
                    if code and verify_code(code, it["harness"]):
                        ok = True
            with lock:
                done += 1
                tot_comp += ct
                if too_long:
                    skipped_len += 1
                if ok:
                    kept += 1
                    fout.write(json.dumps({
                        "id": it["id"],
                        "cat": it["cat"],
                        "prompt": it["prompt"],
                        "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
                        "content": content,
                        "finish_reason": ch.get("finish_reason"),
                        "prompt_tokens": int(u["prompt_tokens"]),
                        "completion_tokens": ct,
                    }) + "\n")
                    fout.flush()
                if done % 40 == 0 or done == len(items):
                    dt = time.perf_counter() - t0
                    print(f"  [{done:4d}/{len(items)}] kept={kept} ({100*kept/done:.1f}%) skip_len={skipped_len} ({tot_comp/max(dt,1):.0f} tok/s)", flush=True)
        except Exception as e:
            with lock:
                done += 1
                print(f"  [ERR {it['id']}] {e}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(worker, enumerate(items)))
    fout.close()
    return {"total": len(items), "kept": kept, "skipped_len": skipped_len, "completion_tokens": tot_comp}
