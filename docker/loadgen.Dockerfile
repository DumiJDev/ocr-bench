FROM golang:1-bookworm AS build
WORKDIR /src
COPY bench/loadgen ./
RUN CGO_ENABLED=0 go build -trimpath -o /loadgen .

FROM debian:bookworm-slim
COPY --from=build /loadgen /loadgen
ENTRYPOINT ["/loadgen"]
