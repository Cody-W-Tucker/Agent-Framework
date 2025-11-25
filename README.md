# Idea

Wanted to copy the paper: (MAKER agent framework)[https://arxiv.org/html/2511.09030v1]

This is the basic idea: models act strange when they don't know what to do.

So you create checks to see if they are acting strange, if they are, try again.

You should also vote on ideas in deterministic flows (if they pass the strange check.)

We can't trust structured outputs or temperature settings here. One of the strangeness checks is if they naturally followed the prompted format. If they write a paragraph when they should write json, the answer is likely wrong and it should be retried.
