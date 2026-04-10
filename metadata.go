package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

type modelMetadata struct {
	Source            string
	Architecture      string
	ContextLength     int
	BlockCount        int
	HeadCount         int
	KVHeadCount       int
	KeyLength         int
	ValueLength       int
	ChatTemplate      string
	RepoID            string
	QuantLabel        string
	FileSizeBytes     int64
	StopSequence      string
	RecommendedTemp   string
	RecommendedTopK   string
	RecommendedTopP   string
	RecommendedRepeat string
}

const (
	ggufTypeUint8 uint32 = iota
	ggufTypeInt8
	ggufTypeUint16
	ggufTypeInt16
	ggufTypeUint32
	ggufTypeInt32
	ggufTypeFloat32
	ggufTypeBool
	ggufTypeString
	ggufTypeArray
	ggufTypeUint64
	ggufTypeInt64
	ggufTypeFloat64
)

func loadModelMetadata(path string) (modelMetadata, error) {
	localMeta, localErr := loadLocalGGUFMetadata(path)
	hfMeta := modelMetadata{}
	hfErr := error(nil)
	if localErr != nil || localMeta.Architecture == "" || localMeta.ContextLength == 0 || localMeta.ChatTemplate == "" || localMeta.StopSequence == "" || localMeta.RecommendedTemp == "" || localMeta.RecommendedTopK == "" || localMeta.RecommendedTopP == "" || localMeta.RecommendedRepeat == "" {
		hfMeta, hfErr = fetchHFMetadataForPath(path)
	}
	meta := mergeModelMetadata(localMeta, hfMeta)

	switch {
	case localErr == nil && hfErr == nil && hfMeta.RepoID != "":
		meta.Source = "本地GGUF + Hugging Face API"
		return meta, nil
	case localErr == nil:
		if meta.Source == "" {
			meta.Source = "本地GGUF"
		}
		return meta, nil
	case hfErr == nil:
		if meta.Source == "" {
			meta.Source = "Hugging Face API"
		}
		return meta, nil
	default:
		if localErr != nil {
			return modelMetadata{}, localErr
		}
		return modelMetadata{}, hfErr
	}
}

func mergeModelMetadata(primary, fallback modelMetadata) modelMetadata {
	out := primary
	if out.Architecture == "" {
		out.Architecture = fallback.Architecture
	}
	if out.ContextLength == 0 {
		out.ContextLength = fallback.ContextLength
	}
	if out.ChatTemplate == "" {
		out.ChatTemplate = fallback.ChatTemplate
	}
	if out.BlockCount == 0 {
		out.BlockCount = fallback.BlockCount
	}
	if out.HeadCount == 0 {
		out.HeadCount = fallback.HeadCount
	}
	if out.KVHeadCount == 0 {
		out.KVHeadCount = fallback.KVHeadCount
	}
	if out.KeyLength == 0 {
		out.KeyLength = fallback.KeyLength
	}
	if out.ValueLength == 0 {
		out.ValueLength = fallback.ValueLength
	}
	if out.StopSequence == "" {
		out.StopSequence = fallback.StopSequence
	}
	if out.RecommendedTemp == "" {
		out.RecommendedTemp = fallback.RecommendedTemp
	}
	if out.RecommendedTopK == "" {
		out.RecommendedTopK = fallback.RecommendedTopK
	}
	if out.RecommendedTopP == "" {
		out.RecommendedTopP = fallback.RecommendedTopP
	}
	if out.RecommendedRepeat == "" {
		out.RecommendedRepeat = fallback.RecommendedRepeat
	}
	if out.RepoID == "" {
		out.RepoID = fallback.RepoID
	}
	if out.QuantLabel == "" {
		out.QuantLabel = fallback.QuantLabel
	}
	if out.FileSizeBytes == 0 {
		out.FileSizeBytes = fallback.FileSizeBytes
	}
	if out.Source == "" {
		out.Source = fallback.Source
	}
	return out
}

func loadLocalGGUFMetadata(path string) (modelMetadata, error) {
	f, err := os.Open(path)
	if err != nil {
		return modelMetadata{}, err
	}
	defer f.Close()

	var magic [4]byte
	if _, err := io.ReadFull(f, magic[:]); err != nil {
		return modelMetadata{}, err
	}
	if string(magic[:]) != "GGUF" {
		return modelMetadata{}, fmt.Errorf("不是 GGUF 文件")
	}

	version, err := readU32(f)
	if err != nil {
		return modelMetadata{}, err
	}
	if version < 2 || version > 3 {
		return modelMetadata{}, fmt.Errorf("不支持的 GGUF 版本：%d", version)
	}

	if _, err := readU64(f); err != nil {
		return modelMetadata{}, err
	}
	kvCount, err := readU64(f)
	if err != nil {
		return modelMetadata{}, err
	}

	meta := modelMetadata{Source: "本地GGUF", QuantLabel: inferQuantLabel(path)}
	if info, err := os.Stat(path); err == nil {
		meta.FileSizeBytes = info.Size()
	}
	contextByKey := make(map[string]int)
	intFields := make(map[string]int)

	for i := uint64(0); i < kvCount; i++ {
		key, err := readGGUFString(f)
		if err != nil {
			return modelMetadata{}, err
		}
		valueType, err := readU32(f)
		if err != nil {
			return modelMetadata{}, err
		}

		switch {
		case key == "general.architecture":
			value, err := readGGUFStringValue(f, valueType)
			if err != nil {
				return modelMetadata{}, err
			}
			meta.Architecture = value
		case key == "tokenizer.chat_template":
			value, err := readGGUFStringValue(f, valueType)
			if err != nil {
				return modelMetadata{}, err
			}
			meta.ChatTemplate = value
		case strings.HasSuffix(key, ".context_length"):
			value, err := readGGUFIntValue(f, valueType)
			if err != nil {
				return modelMetadata{}, err
			}
			contextByKey[key] = value
		case strings.HasSuffix(key, ".block_count") || strings.HasSuffix(key, ".attention.head_count") || strings.HasSuffix(key, ".attention.head_count_kv") || strings.HasSuffix(key, ".attention.key_length") || strings.HasSuffix(key, ".attention.value_length"):
			value, err := readGGUFIntValue(f, valueType)
			if err != nil {
				return modelMetadata{}, err
			}
			intFields[key] = value
		default:
			if err := skipGGUFValue(f, valueType); err != nil {
				return modelMetadata{}, err
			}
		}

	}

	if meta.Architecture != "" {
		if value, ok := contextByKey[meta.Architecture+".context_length"]; ok {
			meta.ContextLength = value
		}
	}
	if meta.ContextLength == 0 {
		for key, value := range contextByKey {
			if strings.HasSuffix(key, ".context_length") {
				meta.ContextLength = value
				break
			}
		}
	}
	if meta.Architecture != "" {
		prefix := meta.Architecture + "."
		meta.BlockCount = intFields[prefix+"block_count"]
		meta.HeadCount = intFields[prefix+"attention.head_count"]
		meta.KVHeadCount = intFields[prefix+"attention.head_count_kv"]
		meta.KeyLength = intFields[prefix+"attention.key_length"]
		meta.ValueLength = intFields[prefix+"attention.value_length"]
	}
	meta.StopSequence = inferStopSequence(meta.ChatTemplate, meta.Architecture)

	if meta.Architecture == "" && meta.ContextLength == 0 && meta.ChatTemplate == "" {
		return modelMetadata{}, fmt.Errorf("未读取到可用的 GGUF 元数据")
	}

	return meta, nil
}

func fetchHFMetadataForPath(path string) (modelMetadata, error) {
	repoID, ok := inferHFRepoID(path)
	if !ok {
		return modelMetadata{}, fmt.Errorf("不是 Hugging Face 缓存路径")
	}

	type hfResponse struct {
		GGUF *struct {
			Architecture  string `json:"architecture"`
			ContextLength int    `json:"context_length"`
			ChatTemplate  string `json:"chat_template"`
		} `json:"gguf"`
	}

	client := &http.Client{Timeout: 5 * time.Second}
	resp, err := client.Get("https://huggingface.co/api/models/" + repoID)
	if err != nil {
		return modelMetadata{}, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return modelMetadata{}, fmt.Errorf("Hugging Face API 返回：%s", resp.Status)
	}

	var payload hfResponse
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return modelMetadata{}, err
	}
	if payload.GGUF == nil {
		return modelMetadata{}, fmt.Errorf("Hugging Face API 未返回 GGUF 元数据")
	}

	meta := modelMetadata{
		Source:        "Hugging Face API",
		Architecture:  payload.GGUF.Architecture,
		ContextLength: payload.GGUF.ContextLength,
		ChatTemplate:  payload.GGUF.ChatTemplate,
		RepoID:        repoID,
	}
	meta.StopSequence = inferStopSequence(meta.ChatTemplate, meta.Architecture)
	if recs, err := fetchHFReadmeRecommendations(client, repoID); err == nil {
		meta = mergeModelMetadata(meta, recs)
		if meta.Source == "" {
			meta.Source = recs.Source
		} else if recs.Source != "" {
			meta.Source += " + README"
		}
	}
	if meta.Architecture == "" && meta.ContextLength == 0 && meta.ChatTemplate == "" {
		return modelMetadata{}, fmt.Errorf("Hugging Face API 元数据为空")
	}
	return meta, nil
}

func fetchHFReadmeRecommendations(client *http.Client, repoID string) (modelMetadata, error) {
	resp, err := client.Get("https://huggingface.co/" + repoID + "/raw/main/README.md")
	if err != nil {
		return modelMetadata{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return modelMetadata{}, fmt.Errorf("README 返回：%s", resp.Status)
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return modelMetadata{}, err
	}
	content := string(body)
	meta := modelMetadata{Source: "Hugging Face README", RepoID: repoID}
	meta.StopSequence = parseReadmeStopSequence(content)
	meta.RecommendedTemp = parseReadmeNumericRecommendation(content, []string{`--temp`, `temperature`, `temp`})
	meta.RecommendedTopK = parseReadmeNumericRecommendation(content, []string{`--top-k`, `top-k`, `top_k`, `top k`})
	meta.RecommendedTopP = parseReadmeNumericRecommendation(content, []string{`--top-p`, `top-p`, `top_p`})
	meta.RecommendedRepeat = parseReadmeNumericRecommendation(content, []string{`--repeat-penalty`, `repeat penalty`, `repeat_penalty`})
	if meta.StopSequence == "" && meta.RecommendedTemp == "" && meta.RecommendedTopK == "" && meta.RecommendedTopP == "" && meta.RecommendedRepeat == "" {
		return modelMetadata{}, fmt.Errorf("README 中未找到推荐参数")
	}
	return meta, nil
}

func inferStopSequence(chatTemplate, architecture string) string {
	candidates := []string{"<end_of_turn>", "<|eot_id|>", "<|im_end|>", "</s>"}
	for _, candidate := range candidates {
		if strings.Contains(chatTemplate, candidate) {
			return candidate
		}
	}
	if strings.HasPrefix(strings.ToLower(architecture), "gemma") {
		return "<end_of_turn>"
	}
	return ""
}

func parseReadmeStopSequence(content string) string {
	section := regexp.MustCompile(`(?is)#+\s*Stop Sequence.*`)
	matched := section.FindString(content)
	if matched == "" {
		return ""
	}
	inline := regexp.MustCompile("`([^`]+)`")
	parts := inline.FindStringSubmatch(matched)
	if len(parts) == 2 {
		return strings.TrimSpace(parts[1])
	}
	return ""
}

func parseReadmeNumericRecommendation(content string, keys []string) string {
	for _, key := range keys {
		pattern := regexp.MustCompile(`(?im)(?:` + regexp.QuoteMeta(key) + `)\s*(?:[:=]|\s)\s*([0-9]+(?:\.[0-9]+)?)`)
		match := pattern.FindStringSubmatch(content)
		if len(match) == 2 {
			return strings.TrimSpace(match[1])
		}
	}
	return ""
}

func inferHFRepoID(path string) (string, bool) {
	cleanPath := filepath.Clean(path)
	parts := strings.Split(cleanPath, string(filepath.Separator))
	for i, part := range parts {
		if strings.HasPrefix(part, "models--") {
			repoID := strings.TrimPrefix(part, "models--")
			repoID = strings.ReplaceAll(repoID, "--", "/")
			if strings.Count(repoID, "/") == 1 {
				return repoID, true
			}
		}
		if part == "models" && i >= 2 && parts[i-1] == ".lmstudio" && i+2 < len(parts) {
			repoID := parts[i+1] + "/" + parts[i+2]
			if strings.Count(repoID, "/") == 1 {
				return repoID, true
			}
		}
	}
	return "", false
}

func inferQuantLabel(path string) string {
	name := strings.ToUpper(filepath.Base(path))
	patterns := []string{"Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_K", "Q4_K_M", "Q4_K_S", "Q4_K", "Q3_K_M", "Q3_K_S", "Q3_K", "BF16", "F16"}
	for _, pattern := range patterns {
		if strings.Contains(name, pattern) {
			return pattern
		}
	}
	return ""
}

func readGGUFStringValue(r io.Reader, valueType uint32) (string, error) {
	if valueType != ggufTypeString {
		if err := skipGGUFValue(r, valueType); err != nil {
			return "", err
		}
		return "", fmt.Errorf("元数据类型不是字符串")
	}
	return readGGUFString(r)
}

func readGGUFIntValue(r io.Reader, valueType uint32) (int, error) {
	switch valueType {
	case ggufTypeUint8:
		v, err := readU8(r)
		return int(v), err
	case ggufTypeInt8:
		v, err := readI8(r)
		return int(v), err
	case ggufTypeUint16:
		v, err := readU16(r)
		return int(v), err
	case ggufTypeInt16:
		v, err := readI16(r)
		return int(v), err
	case ggufTypeUint32:
		v, err := readU32(r)
		return int(v), err
	case ggufTypeInt32:
		v, err := readI32(r)
		return int(v), err
	case ggufTypeUint64:
		v, err := readU64(r)
		return int(v), err
	case ggufTypeInt64:
		v, err := readI64(r)
		return int(v), err
	default:
		if err := skipGGUFValue(r, valueType); err != nil {
			return 0, err
		}
		return 0, fmt.Errorf("元数据类型不是整数")
	}
}

func readGGUFString(r io.Reader) (string, error) {
	length, err := readU64(r)
	if err != nil {
		return "", err
	}
	if length > 16<<20 {
		return "", fmt.Errorf("元数据字符串过大：%d", length)
	}
	buf := make([]byte, length)
	if _, err := io.ReadFull(r, buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

func skipGGUFValue(r io.Reader, valueType uint32) error {
	if size, ok := ggufScalarSize(valueType); ok {
		return skipBytes(r, uint64(size))
	}

	switch valueType {
	case ggufTypeString:
		length, err := readU64(r)
		if err != nil {
			return err
		}
		return skipBytes(r, length)
	case ggufTypeArray:
		elemType, err := readU32(r)
		if err != nil {
			return err
		}
		count, err := readU64(r)
		if err != nil {
			return err
		}
		if size, ok := ggufScalarSize(elemType); ok {
			return skipBytes(r, uint64(size)*count)
		}
		for i := uint64(0); i < count; i++ {
			if err := skipGGUFValue(r, elemType); err != nil {
				return err
			}
		}
		return nil
	default:
		return fmt.Errorf("不支持的 GGUF 元数据类型：%d", valueType)
	}
}

func ggufScalarSize(valueType uint32) (int, bool) {
	switch valueType {
	case ggufTypeUint8, ggufTypeInt8, ggufTypeBool:
		return 1, true
	case ggufTypeUint16, ggufTypeInt16:
		return 2, true
	case ggufTypeUint32, ggufTypeInt32, ggufTypeFloat32:
		return 4, true
	case ggufTypeUint64, ggufTypeInt64, ggufTypeFloat64:
		return 8, true
	default:
		return 0, false
	}
}

func skipBytes(r io.Reader, length uint64) error {
	if length == 0 {
		return nil
	}
	_, err := io.CopyN(io.Discard, r, int64(length))
	return err
}

func readU8(r io.Reader) (uint8, error) {
	var value uint8
	err := binary.Read(r, binary.LittleEndian, &value)
	return value, err
}

func readI8(r io.Reader) (int8, error) {
	var value int8
	err := binary.Read(r, binary.LittleEndian, &value)
	return value, err
}

func readU16(r io.Reader) (uint16, error) {
	var value uint16
	err := binary.Read(r, binary.LittleEndian, &value)
	return value, err
}

func readI16(r io.Reader) (int16, error) {
	var value int16
	err := binary.Read(r, binary.LittleEndian, &value)
	return value, err
}

func readU32(r io.Reader) (uint32, error) {
	var value uint32
	err := binary.Read(r, binary.LittleEndian, &value)
	return value, err
}

func readI32(r io.Reader) (int32, error) {
	var value int32
	err := binary.Read(r, binary.LittleEndian, &value)
	return value, err
}

func readU64(r io.Reader) (uint64, error) {
	var value uint64
	err := binary.Read(r, binary.LittleEndian, &value)
	return value, err
}

func readI64(r io.Reader) (int64, error) {
	var value int64
	err := binary.Read(r, binary.LittleEndian, &value)
	return value, err
}
