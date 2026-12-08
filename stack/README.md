# Stack configuration

These files configure the stores behind KATO in the lesson stack (`../docker-compose.yml`).

`clickhouse/init.sql`, `clickhouse/users.xml`, `clickhouse/logging.xml` and `redis.conf` are copied unchanged from [sevakavakians/kato](https://github.com/sevakavakians/kato) at tag `v8.1.0` (`deployment/config/clickhouse/` and `config/redis.conf`), the release the stack pins. They are byte-identical at `v7.2.1`, the release the stack pinned before. When the KATO pin moves, copy them again from the new tag.

The lesson stack differs from KATO's own deployment file in four ways, all set in `docker-compose.yml`:

- two KATO workers instead of four, for a 2-core machine;
- a memory limit on each service, and a 1 GB cap on Redis;
- Redis evicts only keys that expire (`volatile-lru`). Cached predictions and idle sessions can be evicted under memory pressure; pattern frequencies, emotives and metadata, which have no other copy, cannot;
- the stores are not published to the host, and ClickHouse runs without a raised file-descriptor limit so the stack also starts where Docker may not raise it.
