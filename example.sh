#!/bin/zsh

input1() {
	dd \
		if=/dev/zero \
		bs=1048576 \
		count=127 \
		status=none |
		cat \
			- \
			<(
				dd \
					if=/dev/zero \
					bs=1 \
					count=1048560 \
					status=none
			) \
			<(
				(
					printf '0200 0000'
					printf '0300 0000'
					printf '0500 0000'
					printf '0700 0000'
				) |
					xxd -r -ps
			)
}

input1 | deno example.mjs
