# paper-radar

## Local maintenance

### SeaweedFS: reclaim space from overwritten files

Overwritten or deleted objects keep their space in the SeaweedFS volume files until the
volumes are compacted. The master compacts automatically when garbage exceeds 30%. To compact
by hand, for example after rerunning the initial load:

```bash
# Inspect volumes (sizes and deleted bytes)
docker compose exec seaweedfs sh -c 'echo "volume.list" | weed shell -master=localhost:9333'

# Compact every volume with more than 1% garbage
docker compose exec seaweedfs sh -c 'echo "volume.vacuum -garbageThreshold=0.01" | weed shell -master=localhost:9333'
```

The command fails if an automatic vacuum is already running. Run it again later.
