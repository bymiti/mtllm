FROM --platform=$BUILDPLATFORM golang:1 AS build
ARG TARGETOS TARGETARCH
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY *.go ./
RUN CGO_ENABLED=0 GOOS=$TARGETOS GOARCH=$TARGETARCH go build -trimpath -ldflags="-s -w" -o /out/mtllm .

FROM gcr.io/distroless/static:nonroot
WORKDIR /app
COPY --from=build /out/mtllm /app/mtllm
EXPOSE 8080
ENTRYPOINT ["/app/mtllm"]
